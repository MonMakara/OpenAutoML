"""Isolated local subprocess worker executing persisted supervised training runs."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import LocalStorageService, StorageService
from app.ml_engine.experiments.config import ExperimentSnapshotPayload
from app.ml_engine.training.common import CandidateStatus, TrainingRunStatus, TrainingStage
from app.ml_engine.training.comparison import rank_candidates
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TrainingRunConfig,
    validate_candidate_config,
)
from app.ml_engine.training.runner import execute_training_run
from app.models.dataset import utc_now
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.experiment_repository import SQLAlchemyExperimentRepository
from app.repositories.training_repository import SQLAlchemyTrainingRepository
from app.services.dataset_access import DatasetAccessService
from app.services.split_manifest_store import SplitManifestStore

logger = logging.getLogger(__name__)


def _is_cancel_requested(db_manager: DatabaseManager, run_id: str) -> bool:
    with db_manager.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        run = repo.get_run(run_id)
        return bool(run is not None and run.cancel_requested)


def execute_persisted_training_run(
    run_id: str,
    *,
    db_manager: DatabaseManager,
    storage_service: StorageService,
    settings: Settings | None = None,
) -> None:
    """Execute a persisted `TrainingRun` row end-to-end with live SQLite status updates."""
    t0 = time.perf_counter()
    active_settings = settings or Settings()

    with db_manager.session_scope() as session:
        repo = SQLAlchemyTrainingRepository(session)
        run = repo.get_run(run_id)
        if run is None:
            return
        if run.cancel_requested:
            repo.update_run_fields(
                run,
                status=TrainingRunStatus.CANCELLED.value,
                current_stage=TrainingStage.CANCELLED.value,
                completed_at=utc_now(),
                duration_seconds=0.0,
            )
            return
        repo.update_run_fields(
            run,
            status=TrainingRunStatus.RUNNING.value,
            current_stage=TrainingStage.LOADING_DATA.value,
            worker_pid=os.getpid(),
            started_at=utc_now(),
        )
        snapshot = ExperimentSnapshotPayload.model_validate_json(run.snapshot_json)
        run_config = TrainingRunConfig.model_validate_json(run.run_config_json)
        split_id = run.split_id
        dataset_id = run.dataset_id
        experiment_id = run.experiment_id
        candidate_rows = repo.list_candidates(run_id)
        candidate_id_by_order = {c.execution_order: c.id for c in candidate_rows}
        resolved_candidates = [
            validate_candidate_config(
                CandidateModelConfig(
                    model_id=c.model_id,
                    label=c.label,
                    hyperparameters=json.loads(c.hyperparameters_json),
                    random_state=run_config.random_state
                    if run_config.random_state is not None
                    else snapshot.experiment_config.random_state,
                ),
                problem_type=snapshot.experiment_config.problem_type.value,
                default_random_state=snapshot.experiment_config.random_state,
                primary_metric=snapshot.experiment_config.metrics.primary_metric,
            )
            for c in candidate_rows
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
            splits = exp_repo.list_splits(experiment_id)
            split_rec = next((s for s in splits if s.id == split_id), None)
            if split_rec is None:
                raise RuntimeError("Persisted dataset split metadata could not be found.")
            split_storage_key = split_rec.manifest_storage_key
            split_sha = split_rec.manifest_sha256

        split_store = SplitManifestStore(storage_service)
        split_manifest = split_store.load_verified(
            storage_key=split_storage_key,
            expected_dataset_checksum=ds_checksum,
            expected_manifest_sha256=split_sha,
        )

        def _on_progress(event: dict[str, Any]) -> None:
            cand_idx = int(event.get("current_candidate_index", 0))
            cand_id = candidate_id_by_order.get(cand_idx)
            ev_kind = event.get("candidate_event")

            with db_manager.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                r = repo.get_run(run_id)
                if r is not None:
                    repo.update_run_fields(
                        r,
                        current_stage=event.get("stage", TrainingStage.TRAINING_CANDIDATES.value),
                        current_model_id=event.get("current_model_id"),
                        current_model_label=event.get("current_model_label"),
                        current_fold=int(event.get("current_fold", 0)),
                        total_folds=int(event.get("total_folds", 0)),
                        completed_candidates=int(event.get("completed_candidates", 0)),
                    )
                if cand_id and ev_kind == "started":
                    c_rec = repo.get_candidate(run_id, cand_id)
                    if c_rec is not None:
                        repo.update_candidate_fields(c_rec, status=CandidateStatus.RUNNING.value)
                elif cand_id and ev_kind == "completed":
                    cres = event.get("candidate_result") or {}
                    c_rec = repo.get_candidate(run_id, cand_id)
                    if c_rec is not None:
                        repo.update_candidate_fields(
                            c_rec,
                            status=cres.get("status", CandidateStatus.FAILED.value),
                            evaluation_source=cres.get("evaluation_source"),
                            primary_metric_value=cres.get("primary_metric_value"),
                            primary_metric_std=cres.get("primary_metric_std"),
                            eligible_for_ranking=bool(cres.get("eligible_for_ranking", False)),
                            ineligibility_reason=cres.get("ineligibility_reason"),
                            total_folds=int(cres.get("total_folds", 0)),
                            successful_folds=int(cres.get("successful_folds", 0)),
                            failed_folds=int(cres.get("failed_folds", 0)),
                            effective_hyperparameters_json=json.dumps(
                                cres.get("effective_hyperparameters") or {}, allow_nan=False
                            ),
                            metrics_json=json.dumps(
                                {
                                    "aggregated": cres.get("aggregated_metrics") or {},
                                    "validation": cres.get("validation_metrics"),
                                    "label_mapping": cres.get("label_mapping"),
                                    "target_metadata": cres.get("target_metadata"),
                                    "target_transform_method": cres.get("target_transform_method"),
                                    "diagnostics": cres.get("diagnostics"),
                                },
                                allow_nan=False,
                            ),
                            fold_results_json=json.dumps(
                                cres.get("fold_results") or [], allow_nan=False
                            ),
                            applied_adjustments_json=json.dumps(
                                cres.get("applied_adjustments") or [], allow_nan=False
                            ),
                            warnings_json=json.dumps(cres.get("warnings") or [], allow_nan=False),
                            error_code=cres.get("error_code"),
                            error_message=cres.get("error_message"),
                            fit_duration_seconds=float(cres.get("fit_duration_seconds", 0.0)),
                            validation_duration_seconds=float(
                                cres.get("validation_duration_seconds", 0.0)
                            ),
                            total_duration_seconds=float(cres.get("total_duration_seconds", 0.0)),
                        )

        run_result = execute_training_run(
            df,
            experiment_config=snapshot.experiment_config,
            split_manifest=split_manifest,
            run_config=run_config,
            preprocessing_config=snapshot.preprocessing_config_snapshot,
            resolved_candidates=resolved_candidates,
            cancel_check=lambda: _is_cancel_requested(db_manager, run_id),
            progress_callback=_on_progress,
        )

        comparison = rank_candidates(
            run_result["candidates"],
            primary_metric=snapshot.experiment_config.metrics.primary_metric,
        )

        # Map rank back to each candidate by execution order (match label + model_id).
        rank_by_order: dict[int, int | None] = {}
        for idx, cres in enumerate(run_result["candidates"]):
            matched = next(
                (
                    rc
                    for rc in comparison["ranked_candidates"]
                    if rc["model_id"] == cres["model_id"] and rc["label"] == cres["label"]
                ),
                None,
            )
            rank_by_order[idx] = matched["rank"] if matched is not None else None

        with db_manager.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            r = repo.get_run(run_id)
            if r is None:
                return
            for idx, cres in enumerate(run_result["candidates"]):
                cid = candidate_id_by_order.get(idx)
                if cid is None:
                    continue
                c_rec = repo.get_candidate(run_id, cid)
                if c_rec is not None:
                    repo.update_candidate_fields(
                        c_rec,
                        status=cres.get("status", c_rec.status),
                        rank=rank_by_order.get(idx),
                        evaluation_source=cres.get("evaluation_source"),
                        primary_metric_value=cres.get("primary_metric_value"),
                        primary_metric_std=cres.get("primary_metric_std"),
                        eligible_for_ranking=bool(cres.get("eligible_for_ranking", False)),
                        ineligibility_reason=cres.get("ineligibility_reason"),
                        error_code=cres.get("error_code"),
                        error_message=cres.get("error_message"),
                    )

            final_status = run_result["status"]
            final_stage = (
                TrainingStage.CANCELLED.value
                if final_status == TrainingRunStatus.CANCELLED.value
                else (
                    TrainingStage.FAILED.value
                    if final_status == TrainingRunStatus.FAILED.value
                    else TrainingStage.COMPLETED.value
                )
            )
            # Store compact comparison summary without duplicating all candidate fold payloads.
            compact_comparison = {k: v for k, v in comparison.items() if k != "ranked_candidates"}
            repo.update_run_fields(
                r,
                status=final_status,
                current_stage=final_stage,
                evaluation_source=run_result["evaluation_source"],
                completed_candidates=int(run_result["completed_candidates"]),
                failed_candidates=int(run_result["failed_candidates"]),
                comparison_json=json.dumps(compact_comparison, allow_nan=False),
                warnings_json=json.dumps(run_result.get("warnings") or [], allow_nan=False),
                duration_seconds=round(time.perf_counter() - t0, 4),
                completed_at=utc_now(),
            )
    except Exception as exc:  # noqa: BLE001 — record structured safe failure in DB
        logger.exception("Training worker failed for run %s", run_id)
        raw_msg = str(exc) or "Unexpected worker error during model training."
        storage_prefix = str(active_settings.storage_dir.resolve())
        safe_msg = raw_msg.replace(storage_prefix, "<storage>")[:500]
        with db_manager.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            r = repo.get_run(run_id)
            if r is not None:
                repo.update_run_fields(
                    r,
                    status=TrainingRunStatus.FAILED.value,
                    current_stage=TrainingStage.FAILED.value,
                    error_message=safe_msg,
                    duration_seconds=round(time.perf_counter() - t0, 4),
                    completed_at=utc_now(),
                )


def _main() -> int:
    parser = argparse.ArgumentParser(description="OpenAutoML isolated training worker.")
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
        execute_persisted_training_run(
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
