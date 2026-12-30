"""Isolated local subprocess worker executing persisted hyperparameter optimization runs."""

import argparse
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import LocalStorageService, StorageService
from app.ml_engine.experiments.config import ExperimentSnapshotPayload
from app.ml_engine.optimization.common import (
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.runner import execute_optimization_run
from app.models.dataset import utc_now
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.experiment_repository import SQLAlchemyExperimentRepository
from app.repositories.optimization_repository import (
    OptimizationTrialCreateParams,
    SQLAlchemyOptimizationRepository,
)
from app.services.dataset_access import DatasetAccessService
from app.services.split_manifest_store import SplitManifestStore

logger = logging.getLogger(__name__)


def _is_cancel_requested(db_manager: DatabaseManager, run_id: str) -> bool:
    with db_manager.session_scope() as session:
        rec = SQLAlchemyOptimizationRepository(session).get_run(run_id)
        return bool(rec is not None and rec.cancel_requested)


def _trial_row_to_dict(row: Any) -> dict[str, Any]:
    metrics_blob = json.loads(row.metrics_json) if row.metrics_json else {}
    return {
        "trial_number": row.trial_number,
        "model_id": row.model_id,
        "display_name": row.display_name,
        "is_baseline": row.is_baseline,
        "is_default_reference": row.is_default_reference,
        "status": row.status,
        "evaluation_source": row.evaluation_source,
        "primary_metric_name": row.primary_metric_name,
        "primary_metric_value": row.primary_metric_value,
        "primary_metric_std": row.primary_metric_std,
        "eligible_for_ranking": row.eligible_for_ranking,
        "ineligibility_reason": row.ineligibility_reason,
        "total_folds": row.total_folds,
        "successful_folds": row.successful_folds,
        "failed_folds": row.failed_folds,
        "hyperparameters": json.loads(row.hyperparameters_json or "{}"),
        "effective_hyperparameters": json.loads(row.effective_hyperparameters_json or "{}"),
        "aggregated_metrics": metrics_blob.get("aggregated") or {},
        "fold_results": json.loads(row.fold_results_json or "[]"),
        "applied_adjustments": json.loads(row.applied_adjustments_json or "[]"),
        "warnings": json.loads(row.warnings_json or "[]"),
        "early_stopping_info": json.loads(row.early_stopping_json)
        if row.early_stopping_json
        else None,
        "pruning_reason": row.pruning_reason,
        "error_code": row.error_code,
        "error_message": row.error_message,
        "fit_duration_seconds": row.fit_duration_seconds,
        "validation_duration_seconds": row.validation_duration_seconds,
        "total_duration_seconds": row.total_duration_seconds,
    }


def execute_persisted_optimization_run(
    run_id: str,
    *,
    db_manager: DatabaseManager,
    storage_service: StorageService,
    settings: Settings | None = None,
) -> None:
    """Execute or continue a persisted `OptimizationRun` with live trial-by-trial SQLite writes."""
    t0 = time.perf_counter()
    active_settings = settings or Settings()

    with db_manager.session_scope() as session:
        repo = SQLAlchemyOptimizationRepository(session)
        run = repo.get_run(run_id)
        if run is None:
            return
        if run.cancel_requested:
            repo.update_run_fields(
                run,
                status=OptimizationRunStatus.CANCELLED.value,
                current_stage=OptimizationStage.CANCELLED.value,
                completed_at=utc_now(),
                duration_seconds=run.duration_seconds or 0.0,
            )
            return
        prior_duration = float(run.duration_seconds or 0.0)
        repo.update_run_fields(
            run,
            status=OptimizationRunStatus.RUNNING.value,
            current_stage=OptimizationStage.LOADING_DATA.value,
            worker_pid=os.getpid(),
            started_at=run.started_at or utc_now(),
            completed_at=None,
            error_message=None,
        )
        snapshot = ExperimentSnapshotPayload.model_validate_json(run.snapshot_json)
        run_config = OptimizationRunConfig.model_validate_json(run.run_config_json)
        split_id = run.split_id
        dataset_id = run.dataset_id
        experiment_id = run.experiment_id
        direction = run.direction
        maximize = direction == "maximize"
        existing_rows, _ = repo.list_trials(run_id)
        existing_trials = [
            _trial_row_to_dict(tr)
            for tr in existing_rows
            if tr.status
            in (TrialStatus.COMPLETED.value, TrialStatus.FAILED.value, TrialStatus.PRUNED.value)
        ]

    try:
        with db_manager.session_scope() as session:
            access = DatasetAccessService(
                repository=SQLAlchemyDatasetRepository(session),
                storage=storage_service,
                settings=active_settings,
            )
            ds_rec, df = access.load_ready_dataframe(dataset_id)
            ds_checksum = ds_rec.sha256_checksum

            exp_repo = SQLAlchemyExperimentRepository(session)
            split_rec = next(
                (s for s in exp_repo.list_splits(experiment_id) if s.id == split_id), None
            )
            if split_rec is None:
                raise RuntimeError("Persisted dataset split metadata could not be found.")
            split_key = split_rec.manifest_storage_key
            split_sha = split_rec.manifest_sha256

        split_manifest = SplitManifestStore(storage_service).load_verified(
            storage_key=split_key,
            expected_dataset_checksum=ds_checksum,
            expected_manifest_sha256=split_sha,
        )

        # Track live best score across persisted trials for real-time monitoring
        live_best_score: float | None = None
        live_best_trial_id: str | None = None
        with db_manager.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            r0 = repo.get_run(run_id)
            if r0 is not None:
                live_best_score = r0.best_score
                live_best_trial_id = r0.best_trial_id

        def _on_progress(event: dict[str, Any]) -> None:
            nonlocal live_best_score, live_best_trial_id
            ev_kind = event.get("event")
            t_num = int(event.get("trial_number", 0))
            mid = event.get("model_id")

            with db_manager.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                r = repo.get_run(run_id)
                if r is None:
                    return

                if ev_kind == "trial_started":
                    repo.update_run_fields(
                        r,
                        current_stage=event.get("stage", OptimizationStage.OPTIMIZING.value),
                        current_model_id=mid,
                        current_trial_number=t_num,
                        current_fold=0,
                        total_folds=int(event.get("total_folds", 0)),
                    )
                elif ev_kind == "fold_completed":
                    repo.update_run_fields(
                        r,
                        current_fold=int(event.get("current_fold", 0)),
                        total_folds=int(event.get("total_folds", 0)),
                    )
                elif ev_kind == "trial_completed":
                    tres = event.get("trial_result") or {}
                    existing = repo.get_trial_by_number(run_id, t_num)
                    if existing is None:
                        existing = repo.create_trial(
                            OptimizationTrialCreateParams(
                                optimization_run_id=run_id,
                                trial_number=t_num,
                                model_id=str(tres.get("model_id") or mid or ""),
                                display_name=str(tres.get("display_name") or mid or ""),
                                is_baseline=bool(tres.get("is_baseline", False)),
                                is_default_reference=bool(tres.get("is_default_reference", False)),
                                primary_metric_name=str(
                                    tres.get("primary_metric_name") or r.primary_metric
                                ),
                                hyperparameters_json=json.dumps(
                                    tres.get("hyperparameters") or {}, allow_nan=False
                                ),
                                status=str(tres.get("status", TrialStatus.FAILED.value)),
                            )
                        )
                    repo.update_trial_fields(
                        existing,
                        status=str(tres.get("status", TrialStatus.FAILED.value)),
                        evaluation_source=tres.get("evaluation_source"),
                        primary_metric_value=tres.get("primary_metric_value"),
                        primary_metric_std=tres.get("primary_metric_std"),
                        eligible_for_ranking=bool(tres.get("eligible_for_ranking", False)),
                        ineligibility_reason=tres.get("ineligibility_reason"),
                        total_folds=int(tres.get("total_folds", 0)),
                        successful_folds=int(tres.get("successful_folds", 0)),
                        failed_folds=int(tres.get("failed_folds", 0)),
                        effective_hyperparameters_json=json.dumps(
                            tres.get("effective_hyperparameters") or {}, allow_nan=False
                        ),
                        metrics_json=json.dumps(
                            {"aggregated": tres.get("aggregated_metrics") or {}},
                            allow_nan=False,
                        ),
                        fold_results_json=json.dumps(
                            tres.get("fold_results") or [], allow_nan=False
                        ),
                        applied_adjustments_json=json.dumps(
                            tres.get("applied_adjustments") or [], allow_nan=False
                        ),
                        warnings_json=json.dumps(tres.get("warnings") or [], allow_nan=False),
                        early_stopping_json=json.dumps(
                            tres.get("early_stopping_info"), allow_nan=False
                        )
                        if tres.get("early_stopping_info") is not None
                        else None,
                        pruning_reason=tres.get("pruning_reason"),
                        error_code=tres.get("error_code"),
                        error_message=tres.get("error_message"),
                        fit_duration_seconds=float(tres.get("fit_duration_seconds", 0.0)),
                        validation_duration_seconds=float(
                            tres.get("validation_duration_seconds", 0.0)
                        ),
                        total_duration_seconds=float(tres.get("total_duration_seconds", 0.0)),
                    )

                    val = tres.get("primary_metric_value")
                    if (
                        tres.get("status") == TrialStatus.COMPLETED.value
                        and bool(tres.get("eligible_for_ranking"))
                        and not tres.get("is_baseline")
                        and val is not None
                        and math.isfinite(float(val))
                    ):
                        fval = float(val)
                        is_better = (
                            live_best_score is None
                            or (maximize and fval > live_best_score)
                            or (not maximize and fval < live_best_score)
                        )
                        if is_better:
                            live_best_score = fval
                            live_best_trial_id = existing.id

                    all_db_trials, _ = repo.list_trials(run_id)
                    repo.update_run_fields(
                        r,
                        completed_trials=sum(
                            1 for x in all_db_trials if x.status == TrialStatus.COMPLETED.value
                        ),
                        failed_trials=sum(
                            1 for x in all_db_trials if x.status == TrialStatus.FAILED.value
                        ),
                        pruned_trials=sum(
                            1 for x in all_db_trials if x.status == TrialStatus.PRUNED.value
                        ),
                        best_trial_id=live_best_trial_id,
                        best_score=live_best_score,
                    )

        run_result = execute_optimization_run(
            df,
            experiment_config=snapshot.experiment_config,
            split_manifest=split_manifest,
            run_config=run_config,
            preprocessing_config=snapshot.preprocessing_config_snapshot,
            existing_trials=existing_trials,
            cancel_check=lambda: _is_cancel_requested(db_manager, run_id),
            progress_callback=_on_progress,
        )

        ranking = run_result["ranking"]
        rank_by_num = {
            int(rt["trial_number"]): rt.get("rank")
            for rt in ranking.get("ranked_trials") or []
            if rt.get("trial_number") is not None
        }
        best_trial_num = ranking.get("best_trial_number")

        with db_manager.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            r = repo.get_run(run_id)
            if r is None:
                return

            best_db_id: str | None = None
            all_db_trials, _ = repo.list_trials(run_id)
            for tr in all_db_trials:
                if tr.trial_number in rank_by_num:
                    repo.update_trial_fields(tr, rank=rank_by_num[tr.trial_number])
                if best_trial_num is not None and tr.trial_number == int(best_trial_num):
                    best_db_id = tr.id

            final_status = run_result["status"]
            final_stage = (
                OptimizationStage.CANCELLED.value
                if final_status == OptimizationRunStatus.CANCELLED.value
                else (
                    OptimizationStage.FAILED.value
                    if final_status == OptimizationRunStatus.FAILED.value
                    else OptimizationStage.COMPLETED.value
                )
            )
            compact_ranking = {k: v for k, v in ranking.items() if k != "ranked_trials"}
            repo.update_run_fields(
                r,
                status=final_status,
                current_stage=final_stage,
                evaluation_source=run_result["evaluation_source"],
                completed_trials=int(run_result["completed_trials"]),
                failed_trials=int(run_result["failed_trials"]),
                pruned_trials=int(run_result["pruned_trials"]),
                best_trial_id=best_db_id,
                best_score=ranking.get("best_score"),
                ranking_json=json.dumps(compact_ranking, allow_nan=False),
                warnings_json=json.dumps(run_result.get("warnings") or [], allow_nan=False),
                duration_seconds=round(prior_duration + (time.perf_counter() - t0), 4),
                completed_at=utc_now(),
            )
    except Exception as exc:  # noqa: BLE001 — record safe structured failure
        logger.exception("Optimization worker failed for run %s", run_id)
        raw_msg = str(exc) or "Unexpected worker error during hyperparameter optimization."
        storage_prefix = str(active_settings.storage_dir.resolve())
        safe_msg = raw_msg.replace(storage_prefix, "<storage>")[:500]
        with db_manager.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            r = repo.get_run(run_id)
            if r is not None:
                repo.update_run_fields(
                    r,
                    status=OptimizationRunStatus.FAILED.value,
                    current_stage=OptimizationStage.FAILED.value,
                    error_message=safe_msg,
                    duration_seconds=round(time.perf_counter() - t0, 4),
                    completed_at=utc_now(),
                )


def _main() -> int:
    parser = argparse.ArgumentParser(description="OpenAutoML isolated optimization worker.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--storage-dir", required=True)
    args = parser.parse_args()

    settings = Settings(
        storage_dir=Path(args.storage_dir),
        database_url=args.database_url,
    )
    db_manager = DatabaseManager.from_settings(settings)
    storage = LocalStorageService(settings.storage_dir)
    try:
        execute_persisted_optimization_run(
            args.run_id,
            db_manager=db_manager,
            storage_service=storage,
            settings=settings,
        )
    finally:
        db_manager.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
