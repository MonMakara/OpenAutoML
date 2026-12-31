"""Isolated subprocess worker for comprehensive model evaluation (Step 21 / AML-090)."""

import argparse
import io
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import LocalStorageService
from app.ml_engine.evaluation.baseline import compute_baseline_performance_analysis
from app.ml_engine.evaluation.calibration import compute_calibration_analysis
from app.ml_engine.evaluation.classification_cm import compute_confusion_matrix_bundle
from app.ml_engine.evaluation.classification_errors import compute_classification_error_analysis
from app.ml_engine.evaluation.classification_report import compute_detailed_classification_report
from app.ml_engine.evaluation.common import (
    HELD_OUT_GOVERNANCE_NOTE,
    MAX_REPORT_BYTES,
    EvaluationSourceType,
    EvaluationStatus,
)
from app.ml_engine.evaluation.generalization import compute_generalization_diagnostics
from app.ml_engine.evaluation.held_out import build_test_reuse_summary
from app.ml_engine.evaluation.insights import generate_evaluation_insights
from app.ml_engine.evaluation.pr_analysis import compute_precision_recall_analysis
from app.ml_engine.evaluation.predictions import generate_trusted_predictions
from app.ml_engine.evaluation.regression_advanced import compute_advanced_regression_diagnostics
from app.ml_engine.evaluation.regression_metrics import compute_comprehensive_regression_metrics
from app.ml_engine.evaluation.regression_residuals import (
    compute_comprehensive_residual_diagnostics,
)
from app.ml_engine.evaluation.roc_analysis import compute_roc_analysis
from app.ml_engine.evaluation.sources import resolve_partition_indices
from app.ml_engine.evaluation.threshold_analysis import compute_threshold_analysis
from app.ml_engine.evaluation.uncertainty import (
    compute_independent_bootstrap_ci,
    summarize_cv_fold_uncertainty,
)
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.training.classification.metrics import compute_classification_metrics
from app.ml_engine.training.regression.metrics import compute_regression_metrics
from app.models.dataset import utc_now
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.evaluation_repository import SQLAlchemyEvaluationRepository
from app.services.dataset_access import DatasetAccessService
from app.services.split_manifest_store import SplitManifestStore
from app.services.training_artifact_store import TrainingArtifactStore

logger = logging.getLogger(__name__)


def _parse_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


_ABS_PATH_RE = re.compile(
    r"(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\(?:[A-Za-z0-9._ -]+\\)+[A-Za-z0-9._ -]*"
)


def _redact_paths(message: str, storage_dir: Path) -> str:
    cleaned = message.replace(str(storage_dir), "<storage>")
    cleaned = cleaned.replace(str(storage_dir.resolve()), "<storage>")
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    return cleaned[:1000]


def _extract_parent_context(
    session: Any,
    rec: ModelEvaluation,
) -> dict[str, Any]:
    """Gather CV fold scores & baseline development metrics from parent training/optimization run."""
    cv_folds: list[float] = []
    cv_mean: float | None = None
    cv_std: float | None = None
    baseline_metrics: dict[str, float | None] = {}
    baseline_name = "Dummy Baseline"
    cand_duration: float | None = None
    base_duration: float | None = None
    failed_folds = 0

    if rec.training_run_id:
        run = session.get(TrainingRun, rec.training_run_id)
        if run is not None:
            for c in session.query(TrainingCandidate).filter_by(training_run_id=run.id).all():
                if c.is_baseline and c.status == "completed":
                    baseline_name = c.display_name
                    base_duration = c.total_duration_seconds
                    m_blob = _parse_json(c.metrics_json, {})
                    agg = m_blob.get("aggregated") or {}
                    baseline_metrics = {
                        k: v.get("mean") if isinstance(v, dict) else v for k, v in agg.items()
                    }
                    if (
                        rec.primary_metric not in baseline_metrics
                        and c.primary_metric_value is not None
                    ):
                        baseline_metrics[rec.primary_metric] = c.primary_metric_value
                elif c.id == rec.candidate_or_trial_id:
                    cv_mean = c.primary_metric_value
                    cv_std = c.primary_metric_std
                    cand_duration = c.total_duration_seconds
                    failed_folds = c.failed_folds
                    for f in _parse_json(c.fold_results_json, []):
                        mv = ((f.get("metrics") or {}).get("values") or {}).get(rec.primary_metric)
                        if mv is not None:
                            cv_folds.append(float(mv))
    elif rec.optimization_run_id:
        run = session.get(OptimizationRun, rec.optimization_run_id)
        if run is not None:
            for t in session.query(OptimizationTrial).filter_by(optimization_run_id=run.id).all():
                if t.is_baseline and t.status == "completed":
                    baseline_name = t.display_name
                    base_duration = t.total_duration_seconds
                    m_blob = _parse_json(t.metrics_json, {})
                    agg = m_blob.get("aggregated") or {}
                    baseline_metrics = {
                        k: v.get("mean") if isinstance(v, dict) else v for k, v in agg.items()
                    }
                    if (
                        rec.primary_metric not in baseline_metrics
                        and t.primary_metric_value is not None
                    ):
                        baseline_metrics[rec.primary_metric] = t.primary_metric_value
                elif t.id == rec.candidate_or_trial_id:
                    cv_mean = t.primary_metric_value
                    cv_std = t.primary_metric_std
                    cand_duration = t.total_duration_seconds
                    failed_folds = t.failed_folds
                    for f in _parse_json(t.fold_results_json, []):
                        mv = ((f.get("metrics") or {}).get("values") or {}).get(rec.primary_metric)
                        if mv is not None:
                            cv_folds.append(float(mv))

    return {
        "cv_fold_scores": cv_folds,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "baseline_metrics": baseline_metrics,
        "baseline_name": baseline_name,
        "candidate_duration_seconds": cand_duration,
        "baseline_duration_seconds": base_duration,
        "failed_folds": failed_folds,
    }


def execute_evaluation_job(
    *,
    evaluation_id: str,
    database_url: str,
    storage_dir: Path,
) -> int:
    """Execute one persisted ModelEvaluation inside an isolated worker process."""
    t0 = time.perf_counter()
    settings = Settings(storage_dir=storage_dir, database_url=database_url)
    db = DatabaseManager(database_url)
    storage = LocalStorageService(storage_dir)
    split_store = SplitManifestStore(storage)
    artifact_store = TrainingArtifactStore(storage)

    try:
        with db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.get(evaluation_id)
            if rec is None:
                return 1
            if rec.cancel_requested:
                repo.update_fields(
                    rec,
                    status=EvaluationStatus.CANCELLED.value,
                    completed_at=utc_now(),
                )
                return 0
            repo.update_fields(
                rec,
                status=EvaluationStatus.RUNNING.value,
                worker_pid=os.getpid(),
                started_at=utc_now(),
            )
            eval_cfg = _parse_json(rec.evaluation_config_json, {})
            thr_cfg = _parse_json(rec.threshold_config_json, {})
            exp_rec = session.get(Experiment, rec.experiment_id)
            split_rec = session.get(DatasetSplit, rec.split_id)
            if exp_rec is None or split_rec is None:
                raise RuntimeError("Associated experiment or split manifest record not found.")

            exp_cfg = ExperimentConfig.model_validate(_parse_json(exp_rec.config_json, {}))
            split_manifest = split_store.load_verified(
                storage_key=split_rec.manifest_storage_key,
                expected_dataset_checksum=rec.dataset_checksum,
                expected_manifest_sha256=split_rec.manifest_sha256,
            )

            # Resolve trusted internal artifact record
            if rec.artifact_source == "optimization":
                art_rec = session.get(OptimizationArtifact, rec.artifact_id)
            else:
                art_rec = session.get(TrainingArtifact, rec.artifact_id)
            if art_rec is None:
                raise RuntimeError("Referenced internal model artifact record not found.")

            bundle = artifact_store.load_verified_artifact(
                storage_key=art_rec.storage_key,
                expected_sha256=art_rec.sha256_checksum,
                expected_dataset_checksum=rec.dataset_checksum,
            )
            parent_ctx = _extract_parent_context(session, rec)

            prior_held_out = []
            if rec.evaluation_source == EvaluationSourceType.HELD_OUT_TEST.value:
                prior_recs = repo.list_held_out_for_split(
                    dataset_id=rec.dataset_id,
                    split_id=rec.split_id,
                    exclude_evaluation_id=rec.id,
                )
                prior_held_out = [
                    {
                        "evaluation_id": p.id,
                        "artifact_id": p.artifact_id,
                        "model_id": p.model_id,
                        "training_run_id": p.training_run_id,
                        "optimization_run_id": p.optimization_run_id,
                        "evaluated_at": p.completed_at.isoformat() if p.completed_at else None,
                    }
                    for p in prior_recs
                ]

            # Load dataset inside session via shared DatasetAccessService
            ds_access = DatasetAccessService(
                repository=SQLAlchemyDatasetRepository(session),
                storage=storage,
                settings=settings,
            )
            _ds_rec, df = ds_access.load_ready_dataframe(rec.dataset_id)

            dataset_checksum = rec.dataset_checksum
            eval_source = rec.evaluation_source
            problem_type = rec.problem_type
            primary_metric = rec.primary_metric
            split_id = rec.split_id
            is_repeated_cv = exp_cfg.cross_validation.strategy == "repeated_kfold"
            split_strategy = exp_cfg.split.strategy
            time_column = exp_cfg.split.time_column
            target_column = exp_cfg.target_column

        # Generate predictions strictly via transform/predict (zero refitting)
        row_indices = resolve_partition_indices(split_manifest, eval_source)

        preds = generate_trusted_predictions(
            bundle,
            df,
            row_indices,
            target_column=target_column,
            problem_type=problem_type,
            expected_dataset_checksum=dataset_checksum,
            decision_threshold=thr_cfg.get("decision_threshold"),
            threshold_score_type=str(thr_cfg.get("threshold_score_type") or "probability"),
        )
        feature_slice = df.iloc[preds.row_indices][preds.input_features].reset_index(drop=True)

        warnings: list[str] = list(preds.warnings)
        diagnostics_payload: dict[str, Any] = {
            "evaluation_source": eval_source,
            "problem_type": problem_type,
            "inference_duration_seconds": preds.inference_duration_seconds,
        }
        metrics_summary: dict[str, Any] = {}
        primary_val: float | None = None
        cls_report = None
        cal_payload = None
        reg_metrics_payload = None
        reg_adv_payload = None
        per_class_recalls: dict[str, float | None] | None = None

        if preds.task_family == "classification":
            lm = bundle["label_manager"]
            cls_report = compute_detailed_classification_report(
                preds.y_true,
                preds.y_pred,
                label_manager=lm,
                evaluation_source=eval_source,
                y_proba=preds.y_proba,
                decision_scores=preds.decision_scores,
                averaging=eval_cfg.get("averaging") or exp_cfg.metrics.averaging,
            )
            cm = compute_confusion_matrix_bundle(
                preds.y_true,
                preds.y_pred,
                classes=preds.classes,
                positive_index=preds.positive_index,
                evaluation_source=eval_source,
            )
            roc = compute_roc_analysis(
                preds.y_true,
                classes=preds.classes,
                positive_index=preds.positive_index,
                y_proba=preds.y_proba,
                decision_scores=preds.decision_scores,
                probability_source=preds.probability_source,
                evaluation_source=eval_source,
            )
            pr = compute_precision_recall_analysis(
                preds.y_true,
                classes=preds.classes,
                positive_index=preds.positive_index,
                y_proba=preds.y_proba,
                decision_scores=preds.decision_scores,
                probability_source=preds.probability_source,
                evaluation_source=eval_source,
            )
            cal_payload = compute_calibration_analysis(
                preds.y_true,
                classes=preds.classes,
                positive_index=preds.positive_index,
                y_proba=preds.y_proba,
                probability_source=preds.probability_source,
                evaluation_source=eval_source,
            )
            thr_analysis = compute_threshold_analysis(
                preds.y_true,
                classes=preds.classes,
                positive_index=preds.positive_index,
                evaluation_source=eval_source,
                y_proba=preds.y_proba,
                decision_scores=preds.decision_scores,
            )
            err_analysis = compute_classification_error_analysis(
                preds.row_indices,
                preds.y_true,
                preds.y_pred,
                classes=preds.classes,
                positive_index=preds.positive_index,
                y_proba=preds.y_proba,
                feature_df=feature_slice,
                evaluation_source=eval_source,
            )

            metrics_summary = cls_report
            primary_val = (cls_report.get("metrics") or {}).get(primary_metric, {}).get("value")
            per_class_recalls = {
                r["class_label"]: r["recall"] for r in (cls_report.get("per_class") or [])
            }
            diagnostics_payload.update(
                {
                    "confusion_matrix": cm,
                    "roc": roc,
                    "precision_recall": pr,
                    "calibration": cal_payload,
                    "threshold_analysis": thr_analysis,
                    "errors": err_analysis,
                }
            )
            warnings.extend(cls_report.get("warnings") or [])

            def _boot_metric(yt_b: np.ndarray, yp_b: np.ndarray) -> float | None:
                m = compute_classification_metrics(
                    yt_b,
                    yp_b,
                    label_manager=lm,
                    averaging=cls_report["default_averaging"],
                )
                return (m.get("values") or {}).get(primary_metric)

        else:
            reg_metrics_payload = compute_comprehensive_regression_metrics(
                preds.y_true,
                preds.y_pred,
                evaluation_source=eval_source,
                target_column=target_column,
            )
            residuals = compute_comprehensive_residual_diagnostics(
                preds.y_true,
                preds.y_pred,
                evaluation_source=eval_source,
            )
            reg_adv_payload = compute_advanced_regression_diagnostics(
                preds.row_indices,
                preds.y_true,
                preds.y_pred,
                evaluation_source=eval_source,
                feature_df=feature_slice,
                time_column=time_column,
                split_strategy=split_strategy,
            )
            metrics_summary = reg_metrics_payload
            primary_val = (
                (reg_metrics_payload.get("metrics") or {}).get(primary_metric, {}).get("value")
            )
            diagnostics_payload.update(
                {
                    "residuals": residuals,
                    "advanced_residuals": reg_adv_payload,
                }
            )
            warnings.extend(reg_metrics_payload.get("warnings") or [])

            def _boot_metric(yt_b: np.ndarray, yp_b: np.ndarray) -> float | None:
                m = compute_regression_metrics(yt_b, yp_b)
                return (m.get("values") or {}).get(primary_metric)

        # Uncertainty summaries (honest fold dispersion + optional independent bootstrap CI)
        cv_uncertainty = summarize_cv_fold_uncertainty(
            parent_ctx["cv_fold_scores"],
            metric_name=primary_metric,
            is_repeated_cv=is_repeated_cv,
            from_hyperparameter_optimization=bool(rec.optimization_run_id),
        )
        bootstrap_ci = (
            compute_independent_bootstrap_ci(
                preds.y_true,
                preds.y_pred,
                metric_name=primary_metric,
                metric_fn=_boot_metric,
                evaluation_source=eval_source,
                split_strategy=split_strategy,
                n_bootstrap=int(eval_cfg.get("bootstrap_samples") or 200),
                random_state=int(eval_cfg.get("random_state") or 42),
            )
            if bool(eval_cfg.get("include_bootstrap_ci", True))
            else {"available": False, "reason": "Bootstrap CI disabled by configuration."}
        )
        diagnostics_payload["uncertainty"] = {
            "cv_fold_dispersion": cv_uncertainty,
            "bootstrap_ci": bootstrap_ci,
        }

        # Baseline & Generalization diagnostics
        flat_metrics = {
            k: v.get("value") if isinstance(v, dict) else v
            for k, v in (metrics_summary.get("metrics") or {}).items()
        }
        baseline_comp = None
        if parent_ctx["baseline_metrics"]:
            baseline_comp = compute_baseline_performance_analysis(
                flat_metrics,
                parent_ctx["baseline_metrics"],
                primary_metric=primary_metric,
                evaluation_source=eval_source,
                baseline_name=parent_ctx["baseline_name"],
                candidate_duration_seconds=parent_ctx["candidate_duration_seconds"],
                baseline_duration_seconds=parent_ctx["baseline_duration_seconds"],
            )
        diagnostics_payload["baseline_comparison"] = baseline_comp

        generalization = compute_generalization_diagnostics(
            primary_metric=primary_metric,
            training_score=primary_val
            if eval_source == EvaluationSourceType.TRAINING_DIAGNOSTICS.value
            else None,
            cv_fold_scores=parent_ctx["cv_fold_scores"],
            cv_mean=parent_ctx["cv_mean"],
            cv_std=parent_ctx["cv_std"],
            validation_score=primary_val
            if eval_source == EvaluationSourceType.VALIDATION_PARTITION.value
            else None,
            held_out_test_score=primary_val
            if eval_source == EvaluationSourceType.HELD_OUT_TEST.value
            else None,
            baseline_dev_score=(parent_ctx["baseline_metrics"] or {}).get(primary_metric),
            train_sample_count=len(split_manifest.get("train_indices", [])),
            dev_sample_count=len(split_manifest.get("validation_indices", []))
            or len(split_manifest.get("train_indices", [])),
            test_sample_count=len(split_manifest.get("test_indices", [])),
            failed_folds=parent_ctx["failed_folds"],
            per_class_recalls=per_class_recalls,
        )
        diagnostics_payload["generalization"] = generalization

        test_reuse = (
            build_test_reuse_summary(prior_held_out, split_id=split_id)
            if eval_source == EvaluationSourceType.HELD_OUT_TEST.value
            else None
        )
        if test_reuse and test_reuse.get("warning"):
            warnings.append(test_reuse["warning"])
            diagnostics_payload["governance_note"] = HELD_OUT_GOVERNANCE_NOTE

        insights = generate_evaluation_insights(
            problem_type=problem_type,
            evaluation_source=eval_source,
            classification_report=cls_report,
            calibration=cal_payload,
            regression_metrics=reg_metrics_payload,
            regression_advanced=reg_adv_payload,
            baseline_comparison=baseline_comp,
            generalization=generalization,
            test_reuse_summary=test_reuse,
        )

        # Persist full bounded diagnostics JSON outside SQLite via LocalStorageService("reports")
        diag_bytes = json.dumps(diagnostics_payload, allow_nan=False).encode("utf-8")
        if len(diag_bytes) > MAX_REPORT_BYTES:
            raise RuntimeError(
                f"Evaluation diagnostics payload ({len(diag_bytes)} bytes) exceeds {MAX_REPORT_BYTES} bytes."
            )
        stored_diag = storage.save_stream(
            "reports",
            io.BytesIO(diag_bytes),
            extension=".json",
            max_file_size_bytes=MAX_REPORT_BYTES,
        )

        compact_diag_summary = {
            "inference_duration_seconds": preds.inference_duration_seconds,
            "has_confusion_matrix": "confusion_matrix" in diagnostics_payload,
            "has_roc": bool((diagnostics_payload.get("roc") or {}).get("available")),
            "has_pr": bool((diagnostics_payload.get("precision_recall") or {}).get("available")),
            "has_calibration": bool(
                (diagnostics_payload.get("calibration") or {}).get("available")
            ),
            "has_threshold_analysis": bool(
                (diagnostics_payload.get("threshold_analysis") or {}).get("available")
            ),
            "has_residuals": bool((diagnostics_payload.get("residuals") or {}).get("available")),
            "has_advanced_residuals": bool(
                (diagnostics_payload.get("advanced_residuals") or {}).get("available")
            ),
            "beats_baseline": (
                baseline_comp.get("beats_baseline_on_primary") if baseline_comp else None
            ),
        }

        sw_versions = {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        }
        elapsed = round(time.perf_counter() - t0, 4)

        with db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            rec_done = repo.get(evaluation_id)
            if rec_done is None:
                return 1
            repo.update_fields(
                rec_done,
                status=EvaluationStatus.COMPLETED.value,
                primary_metric_value=primary_val,
                n_observations=int(len(preds.y_true)),
                unique_observations=int(len(set(preds.row_indices.tolist()))),
                metrics_summary_json=json.dumps(metrics_summary, allow_nan=False),
                diagnostics_summary_json=json.dumps(compact_diag_summary, allow_nan=False),
                diagnostics_storage_key=stored_diag.storage_key,
                insights_json=json.dumps(insights, allow_nan=False),
                test_reuse_json=json.dumps(test_reuse, allow_nan=False) if test_reuse else None,
                software_versions_json=json.dumps(sw_versions, allow_nan=False),
                warnings_json=json.dumps(warnings, allow_nan=False),
                duration_seconds=elapsed,
                completed_at=utc_now(),
                is_immutable=(eval_source == EvaluationSourceType.HELD_OUT_TEST.value),
            )
        return 0
    except Exception as exc:  # noqa: BLE001
        safe_msg = _redact_paths(str(exc), storage_dir)
        try:
            with db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                rec_err = repo.get(evaluation_id)
                if rec_err is not None and not rec_err.is_immutable:
                    repo.update_fields(
                        rec_err,
                        status=EvaluationStatus.FAILED.value,
                        error_message=safe_msg,
                        duration_seconds=round(time.perf_counter() - t0, 4),
                        completed_at=utc_now(),
                    )
        except Exception:  # noqa: BLE001
            logger.exception("Failed persisting evaluation failure for %s", evaluation_id)
        return 1
    finally:
        db.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAutoML model evaluation worker")
    parser.add_argument("--evaluation-id", required=True)
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--storage-dir", required=True)
    args = parser.parse_args()
    code = execute_evaluation_job(
        evaluation_id=args.evaluation_id,
        database_url=args.database_url,
        storage_dir=Path(args.storage_dir),
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
