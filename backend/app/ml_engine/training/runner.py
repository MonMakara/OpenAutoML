"""Multi-model supervised training runner with transparent profiles & cancellation."""

from collections.abc import Callable
import time
from typing import Any

import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.trainer import train_single_classification_candidate
from app.ml_engine.training.common import (
    CandidateStatus,
    EvaluationSource,
    TrainingRunStatus,
    TrainingStage,
    is_regression_problem,
)
from app.ml_engine.training.configuration import (
    ResolvedCandidateConfig,
    TrainingRunConfig,
    resolve_training_candidates,
)
from app.ml_engine.training.cross_validation import (
    materialize_cv_folds,
    run_classification_cross_validation,
    run_regression_cross_validation,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.registry import ModelRegistry
from app.ml_engine.training.regression.diagnostics import (
    compute_cv_oof_diagnostics,
    compute_regression_diagnostics,
)
from app.ml_engine.training.regression.target import validate_and_extract_regression_target
from app.ml_engine.training.regression.trainer import (
    RegressionCandidateOutcome,
    train_single_regression_candidate,
)

TRAINING_PROFILES_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "fast",
        "label": "Fast",
        "description": (
            "Trains a compact set of computationally inexpensive classifiers plus a baseline. "
            "Useful for quick iteration; does not guarantee the best possible model."
        ),
    },
    {
        "id": "balanced",
        "label": "Balanced (Recommended)",
        "description": (
            "Trains a diverse mix of linear, tree, ensemble, and gradient boosting classifiers "
            "plus a baseline. Does not perform automatic hyperparameter search."
        ),
    },
    {
        "id": "thorough",
        "label": "Thorough",
        "description": (
            "Evaluates all available core classification algorithms (within configured candidate "
            "and time budgets) plus a baseline. Higher runtime on moderate datasets."
        ),
    },
    {
        "id": "custom",
        "label": "Custom",
        "description": (
            "Trains only the explicitly selected candidate models and validated hyperparameters."
        ),
    },
)

REGRESSION_TRAINING_PROFILES_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "fast",
        "label": "Fast",
        "description": (
            "Trains a compact set of fast regressors (Linear, Ridge, Decision Tree, Histogram "
            "Gradient Boosting) plus a DummyRegressor baseline. Useful for quick iteration; "
            "does not perform automatic hyperparameter search."
        ),
    },
    {
        "id": "balanced",
        "label": "Balanced (Recommended)",
        "description": (
            "Trains a diverse mix of linear, regularized, robust, tree, ensemble, and gradient "
            "boosting regressors plus a baseline. Does not perform automatic hyperparameter search."
        ),
    },
    {
        "id": "thorough",
        "label": "Thorough",
        "description": (
            "Evaluates all available core regression algorithms (within configured candidate "
            "and time budgets) plus a baseline. Higher runtime on moderate datasets."
        ),
    },
    {
        "id": "custom",
        "label": "Custom",
        "description": (
            "Trains only the explicitly selected regression algorithms and validated hyperparameters."
        ),
    },
)


def _format_holdout_as_candidate_result(outcome: Any) -> dict[str, Any]:
    """Normalize a holdout validation `CandidateTrainingOutcome` to the shared candidate dict."""
    metrics_payload = outcome.metrics or {}
    val_map = metrics_payload.get("values") or {}
    aggregated = {
        m_name: {
            "mean": val,
            "std": None,
            "min": val,
            "max": val,
            "n_valid_folds": 1 if val is not None else 0,
        }
        for m_name, val in val_map.items()
    }
    eligible = (
        outcome.status == CandidateStatus.COMPLETED.value
        and outcome.primary_metric_value is not None
    )
    ineligible_reason = None
    if outcome.status != CandidateStatus.COMPLETED.value:
        ineligible_reason = outcome.error_message or "Candidate training failed."
    elif outcome.primary_metric_value is None:
        ineligible_reason = f"Primary metric '{outcome.primary_metric_name}' was unavailable on the validation partition."

    return {
        "model_id": outcome.model_id,
        "display_name": outcome.display_name,
        "label": outcome.label,
        "is_baseline": outcome.is_baseline,
        "status": outcome.status,
        "evaluation_source": EvaluationSource.VALIDATION_PARTITION.value,
        "primary_metric_name": outcome.primary_metric_name,
        "primary_metric_value": outcome.primary_metric_value,
        "primary_metric_std": None,
        "eligible_for_ranking": eligible,
        "ineligibility_reason": ineligible_reason,
        "cv_strategy": None,
        "total_folds": 0,
        "successful_folds": 0,
        "failed_folds": 0,
        "aggregated_metrics": aggregated,
        "validation_metrics": metrics_payload,
        "fold_results": [],
        "effective_hyperparameters": outcome.effective_hyperparameters,
        "applied_adjustments": outcome.applied_adjustments,
        "warnings": outcome.warnings,
        "error_code": outcome.error_code,
        "error_message": outcome.error_message,
        "fit_duration_seconds": outcome.fit_duration_seconds,
        "validation_duration_seconds": outcome.validation_duration_seconds,
        "total_duration_seconds": outcome.total_duration_seconds,
        "label_mapping": outcome.label_mapping,
    }


def execute_classification_training_run(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    run_config: TrainingRunConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    resolved_candidates: list[ResolvedCandidateConfig] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Execute a multi-model classification training run sequentially on permitted data only.

    Never reads or evaluates `split_manifest['test_indices']`.
    """
    t0 = time.perf_counter()

    if experiment_config.problem_type.value not in (
        ProblemType.BINARY_CLASSIFICATION.value,
        ProblemType.MULTICLASS_CLASSIFICATION.value,
    ):
        raise TrainingCompatibilityError(
            "Classification training runner supports binary and multiclass classification only."
        )

    use_cv = bool(experiment_config.cross_validation.enabled)
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    val_ids = [int(i) for i in split_manifest.get("validation_indices", [])]
    if not use_cv and len(val_ids) == 0:
        raise TrainingCompatibilityError(
            "Cross-validation is disabled and split has no validation partition. "
            "Enable cross-validation or use a 3-way split so held-out test data is never used "
            "for model selection."
        )

    max_models = experiment_config.resources.max_candidate_models
    candidates = resolved_candidates or resolve_training_candidates(
        run_config,
        problem_type=experiment_config.problem_type.value,
        default_random_state=experiment_config.random_state,
        max_candidate_models=max_models,
        primary_metric=experiment_config.metrics.primary_metric,
        registry=registry,
    )

    max_duration = (
        run_config.max_training_duration_seconds
        if run_config.max_training_duration_seconds is not None
        else experiment_config.resources.max_training_duration_seconds
    )
    max_workers = (
        run_config.max_cpu_workers
        if run_config.max_cpu_workers is not None
        else experiment_config.resources.max_cpu_workers
    )
    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot

    label_mgr = TargetLabelManager(
        problem_type=experiment_config.problem_type.value,
        positive_label=experiment_config.metrics.positive_label,
    ).fit(df.iloc[train_ids][experiment_config.target_column])

    folds = materialize_cv_folds(df, experiment_config, split_manifest, label_mgr) if use_cv else []

    candidate_results: list[dict[str, Any]] = []
    run_warnings: list[str] = []
    was_cancelled = False
    budget_exceeded = False

    for idx, cand in enumerate(candidates):
        if cancel_check is not None and cancel_check():
            was_cancelled = True
            candidate_results.append(
                {
                    "model_id": cand.model_id,
                    "display_name": cand.display_name,
                    "label": cand.label,
                    "is_baseline": cand.is_baseline,
                    "status": CandidateStatus.CANCELLED.value,
                    "evaluation_source": (
                        EvaluationSource.CROSS_VALIDATION.value
                        if use_cv
                        else EvaluationSource.VALIDATION_PARTITION.value
                    ),
                    "primary_metric_name": experiment_config.metrics.primary_metric,
                    "primary_metric_value": None,
                    "primary_metric_std": None,
                    "eligible_for_ranking": False,
                    "ineligibility_reason": "Cancelled before starting.",
                    "total_folds": len(folds),
                    "successful_folds": 0,
                    "failed_folds": 0,
                    "aggregated_metrics": {},
                    "fold_results": [],
                    "effective_hyperparameters": dict(cand.hyperparameters),
                    "applied_adjustments": [],
                    "warnings": [],
                    "error_code": "Cancelled",
                    "error_message": "Training run was cancelled.",
                    "fit_duration_seconds": 0.0,
                    "validation_duration_seconds": 0.0,
                    "total_duration_seconds": 0.0,
                    "label_mapping": label_mgr.to_dict(),
                }
            )
            continue

        elapsed = time.perf_counter() - t0
        if idx > 0 and elapsed >= max_duration:
            budget_exceeded = True
            candidate_results.append(
                {
                    "model_id": cand.model_id,
                    "display_name": cand.display_name,
                    "label": cand.label,
                    "is_baseline": cand.is_baseline,
                    "status": CandidateStatus.SKIPPED.value,
                    "evaluation_source": (
                        EvaluationSource.CROSS_VALIDATION.value
                        if use_cv
                        else EvaluationSource.VALIDATION_PARTITION.value
                    ),
                    "primary_metric_name": experiment_config.metrics.primary_metric,
                    "primary_metric_value": None,
                    "primary_metric_std": None,
                    "eligible_for_ranking": False,
                    "ineligibility_reason": (
                        f"Skipped because elapsed duration ({elapsed:.1f}s) reached the "
                        f"configured duration budget ({max_duration}s)."
                    ),
                    "total_folds": len(folds),
                    "successful_folds": 0,
                    "failed_folds": 0,
                    "aggregated_metrics": {},
                    "fold_results": [],
                    "effective_hyperparameters": dict(cand.hyperparameters),
                    "applied_adjustments": [],
                    "warnings": [],
                    "error_code": "DurationBudgetExceeded",
                    "error_message": "Skipped due to configured training duration budget.",
                    "fit_duration_seconds": 0.0,
                    "validation_duration_seconds": 0.0,
                    "total_duration_seconds": 0.0,
                    "label_mapping": label_mgr.to_dict(),
                }
            )
            continue

        if progress_callback is not None:
            progress_callback(
                {
                    "stage": TrainingStage.TRAINING_CANDIDATES.value,
                    "current_candidate_index": idx,
                    "current_model_id": cand.model_id,
                    "current_model_label": cand.label,
                    "current_fold": 0,
                    "total_folds": len(folds),
                    "completed_candidates": idx,
                    "total_candidates": len(candidates),
                    "candidate_event": "started",
                }
            )

        if use_cv:

            def _on_fold(
                done_fold: int, tot_folds: int, _idx: int = idx, _cand: Any = cand
            ) -> None:
                if progress_callback is not None:
                    progress_callback(
                        {
                            "stage": TrainingStage.TRAINING_CANDIDATES.value,
                            "current_candidate_index": _idx,
                            "current_model_id": _cand.model_id,
                            "current_model_label": _cand.label,
                            "current_fold": done_fold,
                            "total_folds": tot_folds,
                            "completed_candidates": _idx,
                            "total_candidates": len(candidates),
                            "candidate_event": "fold_completed",
                        }
                    )

            cand_res = run_classification_cross_validation(
                df,
                experiment_config=experiment_config,
                folds=folds,
                candidate=cand,
                label_manager=label_mgr,
                preprocessing_config=eff_prep,
                max_cpu_workers=max_workers,
                cancel_check=cancel_check,
                on_fold_complete=_on_fold,
                registry=registry,
            )
            if cand_res["status"] == CandidateStatus.CANCELLED.value:
                was_cancelled = True
        else:
            outcome = train_single_classification_candidate(
                df,
                experiment_config=experiment_config,
                split_manifest=split_manifest,
                candidate=cand,
                preprocessing_config=eff_prep,
                max_cpu_workers=max_workers,
                preserve_fitted_pipeline=False,
                registry=registry,
            )
            cand_res = _format_holdout_as_candidate_result(outcome)

        candidate_results.append(cand_res)
        if progress_callback is not None:
            progress_callback(
                {
                    "stage": TrainingStage.TRAINING_CANDIDATES.value,
                    "current_candidate_index": idx,
                    "current_model_id": cand.model_id,
                    "current_model_label": cand.label,
                    "current_fold": len(folds),
                    "total_folds": len(folds),
                    "completed_candidates": idx + 1,
                    "total_candidates": len(candidates),
                    "candidate_event": "completed",
                    "candidate_result": cand_res,
                }
            )

    if budget_exceeded:
        run_warnings.append(
            f"Configured duration target ({max_duration}s) reached; remaining candidate(s) were skipped."
        )

    n_completed = sum(
        1 for c in candidate_results if c["status"] == CandidateStatus.COMPLETED.value
    )
    n_failed = sum(1 for c in candidate_results if c["status"] == CandidateStatus.FAILED.value)
    n_skipped = sum(1 for c in candidate_results if c["status"] == CandidateStatus.SKIPPED.value)

    if was_cancelled:
        final_status = TrainingRunStatus.CANCELLED.value
    elif n_completed == len(candidates):
        final_status = TrainingRunStatus.COMPLETED.value
    elif n_completed > 0 and (n_failed > 0 or n_skipped > 0):
        final_status = TrainingRunStatus.PARTIALLY_COMPLETED.value
    else:
        final_status = TrainingRunStatus.FAILED.value

    return {
        "status": final_status,
        "evaluation_source": (
            EvaluationSource.CROSS_VALIDATION.value
            if use_cv
            else EvaluationSource.VALIDATION_PARTITION.value
        ),
        "primary_metric": experiment_config.metrics.primary_metric,
        "label_mapping": label_mgr.to_dict(),
        "total_candidates": len(candidates),
        "completed_candidates": n_completed,
        "failed_candidates": n_failed,
        "skipped_candidates": n_skipped,
        "candidates": candidate_results,
        "warnings": run_warnings,
        "duration_seconds": round(time.perf_counter() - t0, 4),
    }


def _format_regression_holdout_as_candidate_result(
    outcome: RegressionCandidateOutcome,
    *,
    collect_predictions: bool = False,
) -> dict[str, Any]:
    """Normalize a holdout `RegressionCandidateOutcome` to the shared candidate dict."""
    metrics_payload = outcome.metrics or {}
    val_map = metrics_payload.get("values") or {}
    aggregated = {
        m_name: {
            "mean": val,
            "std": None,
            "min": val,
            "max": val,
            "n_valid_folds": 1 if val is not None else 0,
        }
        for m_name, val in val_map.items()
    }
    eligible = (
        outcome.status == CandidateStatus.COMPLETED.value
        and outcome.primary_metric_value is not None
    )
    ineligible_reason = None
    if outcome.status != CandidateStatus.COMPLETED.value:
        ineligible_reason = outcome.error_message or "Candidate training failed."
    elif outcome.primary_metric_value is None:
        ineligible_reason = f"Primary metric '{outcome.primary_metric_name}' was unavailable on the validation partition."

    out: dict[str, Any] = {
        "model_id": outcome.model_id,
        "display_name": outcome.display_name,
        "label": outcome.label,
        "is_baseline": outcome.is_baseline,
        "status": outcome.status,
        "evaluation_source": EvaluationSource.VALIDATION_PARTITION.value,
        "primary_metric_name": outcome.primary_metric_name,
        "primary_metric_value": outcome.primary_metric_value,
        "primary_metric_std": None,
        "eligible_for_ranking": eligible,
        "ineligibility_reason": ineligible_reason,
        "cv_strategy": None,
        "total_folds": 0,
        "successful_folds": 0,
        "failed_folds": 0,
        "aggregated_metrics": aggregated,
        "validation_metrics": metrics_payload,
        "fold_results": [],
        "effective_hyperparameters": outcome.effective_hyperparameters,
        "applied_adjustments": outcome.applied_adjustments,
        "warnings": outcome.warnings,
        "error_code": outcome.error_code,
        "error_message": outcome.error_message,
        "fit_duration_seconds": outcome.fit_duration_seconds,
        "validation_duration_seconds": outcome.validation_duration_seconds,
        "total_duration_seconds": outcome.total_duration_seconds,
        "target_metadata": outcome.target_metadata,
        "target_transform_method": outcome.target_transform_method,
    }
    if (
        collect_predictions
        and outcome.validation_actual is not None
        and outcome.validation_predicted is not None
    ):
        out["_holdout_predictions"] = {
            "y_true": outcome.validation_actual,
            "y_pred": outcome.validation_predicted,
        }
    return out


def execute_regression_training_run(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    run_config: TrainingRunConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    resolved_candidates: list[ResolvedCandidateConfig] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Execute a multi-model regression training run sequentially on permitted data only.

    Never reads or evaluates `split_manifest['test_indices']`.
    """
    t0 = time.perf_counter()

    if experiment_config.problem_type.value != ProblemType.REGRESSION.value:
        raise TrainingCompatibilityError(
            "Regression training runner supports regression experiments only."
        )
    if experiment_config.imbalance.strategy != "none":
        raise TrainingCompatibilityError(
            f"Class imbalance strategy '{experiment_config.imbalance.strategy}' is not supported "
            "for regression experiments."
        )

    use_cv = bool(experiment_config.cross_validation.enabled)
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    val_ids = [int(i) for i in split_manifest.get("validation_indices", [])]
    if not use_cv and len(val_ids) == 0:
        raise TrainingCompatibilityError(
            "Cross-validation is disabled and split has no validation partition. "
            "Enable cross-validation or use a 3-way split so held-out test data is never used "
            "for model selection."
        )

    max_models = experiment_config.resources.max_candidate_models
    candidates = resolved_candidates or resolve_training_candidates(
        run_config,
        problem_type=ProblemType.REGRESSION.value,
        default_random_state=experiment_config.random_state,
        max_candidate_models=max_models,
        primary_metric=experiment_config.metrics.primary_metric,
        registry=registry,
    )

    max_duration = (
        run_config.max_training_duration_seconds
        if run_config.max_training_duration_seconds is not None
        else experiment_config.resources.max_training_duration_seconds
    )
    max_workers = (
        run_config.max_cpu_workers
        if run_config.max_cpu_workers is not None
        else experiment_config.resources.max_cpu_workers
    )
    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    target_transform = run_config.target_transform

    target_meta = validate_and_extract_regression_target(
        df.iloc[train_ids][experiment_config.target_column],
        target_column=experiment_config.target_column,
        require_non_constant=True,
    ).to_metadata_dict()

    folds = materialize_cv_folds(df, experiment_config, split_manifest) if use_cv else []

    candidate_results: list[dict[str, Any]] = []
    run_warnings: list[str] = []
    was_cancelled = False
    budget_exceeded = False

    for idx, cand in enumerate(candidates):
        if cancel_check is not None and cancel_check():
            was_cancelled = True
            candidate_results.append(
                {
                    "model_id": cand.model_id,
                    "display_name": cand.display_name,
                    "label": cand.label,
                    "is_baseline": cand.is_baseline,
                    "status": CandidateStatus.CANCELLED.value,
                    "evaluation_source": (
                        EvaluationSource.CROSS_VALIDATION.value
                        if use_cv
                        else EvaluationSource.VALIDATION_PARTITION.value
                    ),
                    "primary_metric_name": experiment_config.metrics.primary_metric,
                    "primary_metric_value": None,
                    "primary_metric_std": None,
                    "eligible_for_ranking": False,
                    "ineligibility_reason": "Cancelled before starting.",
                    "total_folds": len(folds),
                    "successful_folds": 0,
                    "failed_folds": 0,
                    "aggregated_metrics": {},
                    "fold_results": [],
                    "effective_hyperparameters": dict(cand.hyperparameters),
                    "applied_adjustments": [],
                    "warnings": [],
                    "error_code": "Cancelled",
                    "error_message": "Training run was cancelled.",
                    "fit_duration_seconds": 0.0,
                    "validation_duration_seconds": 0.0,
                    "total_duration_seconds": 0.0,
                    "target_metadata": target_meta,
                    "target_transform_method": target_transform.method,
                }
            )
            continue

        elapsed = time.perf_counter() - t0
        if idx > 0 and elapsed >= max_duration:
            budget_exceeded = True
            candidate_results.append(
                {
                    "model_id": cand.model_id,
                    "display_name": cand.display_name,
                    "label": cand.label,
                    "is_baseline": cand.is_baseline,
                    "status": CandidateStatus.SKIPPED.value,
                    "evaluation_source": (
                        EvaluationSource.CROSS_VALIDATION.value
                        if use_cv
                        else EvaluationSource.VALIDATION_PARTITION.value
                    ),
                    "primary_metric_name": experiment_config.metrics.primary_metric,
                    "primary_metric_value": None,
                    "primary_metric_std": None,
                    "eligible_for_ranking": False,
                    "ineligibility_reason": (
                        f"Skipped because elapsed duration ({elapsed:.1f}s) reached the "
                        f"configured duration budget ({max_duration}s)."
                    ),
                    "total_folds": len(folds),
                    "successful_folds": 0,
                    "failed_folds": 0,
                    "aggregated_metrics": {},
                    "fold_results": [],
                    "effective_hyperparameters": dict(cand.hyperparameters),
                    "applied_adjustments": [],
                    "warnings": [],
                    "error_code": "DurationBudgetExceeded",
                    "error_message": "Skipped due to configured training duration budget.",
                    "fit_duration_seconds": 0.0,
                    "validation_duration_seconds": 0.0,
                    "total_duration_seconds": 0.0,
                    "target_metadata": target_meta,
                    "target_transform_method": target_transform.method,
                }
            )
            continue

        if progress_callback is not None:
            progress_callback(
                {
                    "stage": TrainingStage.TRAINING_CANDIDATES.value,
                    "current_candidate_index": idx,
                    "current_model_id": cand.model_id,
                    "current_model_label": cand.label,
                    "current_fold": 0,
                    "total_folds": len(folds),
                    "completed_candidates": idx,
                    "total_candidates": len(candidates),
                    "candidate_event": "started",
                }
            )

        if use_cv:

            def _on_fold(
                done_fold: int, tot_folds: int, _idx: int = idx, _cand: Any = cand
            ) -> None:
                if progress_callback is not None:
                    progress_callback(
                        {
                            "stage": TrainingStage.TRAINING_CANDIDATES.value,
                            "current_candidate_index": _idx,
                            "current_model_id": _cand.model_id,
                            "current_model_label": _cand.label,
                            "current_fold": done_fold,
                            "total_folds": tot_folds,
                            "completed_candidates": _idx,
                            "total_candidates": len(candidates),
                            "candidate_event": "fold_completed",
                        }
                    )

            cand_res = run_regression_cross_validation(
                df,
                experiment_config=experiment_config,
                folds=folds,
                candidate=cand,
                preprocessing_config=eff_prep,
                target_transform=target_transform,
                max_cpu_workers=max_workers,
                cancel_check=cancel_check,
                on_fold_complete=_on_fold,
                collect_oof=True,
                registry=registry,
            )
            oof_folds = cand_res.pop("_oof_folds", None)
            if cand_res["status"] == CandidateStatus.COMPLETED.value and oof_folds:
                cand_res["diagnostics"] = compute_cv_oof_diagnostics(
                    oof_folds,
                    cv_strategy=experiment_config.cross_validation.strategy,
                )
            else:
                cand_res["diagnostics"] = None
            if cand_res["status"] == CandidateStatus.CANCELLED.value:
                was_cancelled = True
        else:
            outcome = train_single_regression_candidate(
                df,
                experiment_config=experiment_config,
                split_manifest=split_manifest,
                candidate=cand,
                preprocessing_config=eff_prep,
                target_transform=target_transform,
                max_cpu_workers=max_workers,
                preserve_fitted_pipeline=False,
                registry=registry,
            )
            cand_res = _format_regression_holdout_as_candidate_result(
                outcome, collect_predictions=True
            )
            holdout_preds = cand_res.pop("_holdout_predictions", None)
            if cand_res["status"] == CandidateStatus.COMPLETED.value and holdout_preds:
                cand_res["diagnostics"] = compute_regression_diagnostics(
                    holdout_preds["y_true"],
                    holdout_preds["y_pred"],
                    evaluation_source=EvaluationSource.VALIDATION_PARTITION.value,
                )
            else:
                cand_res["diagnostics"] = None

        candidate_results.append(cand_res)
        if progress_callback is not None:
            progress_callback(
                {
                    "stage": TrainingStage.TRAINING_CANDIDATES.value,
                    "current_candidate_index": idx,
                    "current_model_id": cand.model_id,
                    "current_model_label": cand.label,
                    "current_fold": len(folds),
                    "total_folds": len(folds),
                    "completed_candidates": idx + 1,
                    "total_candidates": len(candidates),
                    "candidate_event": "completed",
                    "candidate_result": cand_res,
                }
            )

    if budget_exceeded:
        run_warnings.append(
            f"Configured duration target ({max_duration}s) reached; remaining candidate(s) were skipped."
        )

    n_completed = sum(
        1 for c in candidate_results if c["status"] == CandidateStatus.COMPLETED.value
    )
    n_failed = sum(1 for c in candidate_results if c["status"] == CandidateStatus.FAILED.value)
    n_skipped = sum(1 for c in candidate_results if c["status"] == CandidateStatus.SKIPPED.value)

    if was_cancelled:
        final_status = TrainingRunStatus.CANCELLED.value
    elif n_completed == len(candidates):
        final_status = TrainingRunStatus.COMPLETED.value
    elif n_completed > 0 and (n_failed > 0 or n_skipped > 0):
        final_status = TrainingRunStatus.PARTIALLY_COMPLETED.value
    else:
        final_status = TrainingRunStatus.FAILED.value

    return {
        "status": final_status,
        "evaluation_source": (
            EvaluationSource.CROSS_VALIDATION.value
            if use_cv
            else EvaluationSource.VALIDATION_PARTITION.value
        ),
        "primary_metric": experiment_config.metrics.primary_metric,
        "target_metadata": target_meta,
        "target_transform_method": target_transform.method,
        "total_candidates": len(candidates),
        "completed_candidates": n_completed,
        "failed_candidates": n_failed,
        "skipped_candidates": n_skipped,
        "candidates": candidate_results,
        "warnings": run_warnings,
        "duration_seconds": round(time.perf_counter() - t0, 4),
    }


def execute_training_run(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    run_config: TrainingRunConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    resolved_candidates: list[ResolvedCandidateConfig] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Task-aware supervised training dispatcher for classification and regression."""
    if is_regression_problem(experiment_config.problem_type.value):
        return execute_regression_training_run(
            df,
            experiment_config=experiment_config,
            split_manifest=split_manifest,
            run_config=run_config,
            preprocessing_config=preprocessing_config,
            resolved_candidates=resolved_candidates,
            cancel_check=cancel_check,
            progress_callback=progress_callback,
            registry=registry,
        )
    return execute_classification_training_run(
        df,
        experiment_config=experiment_config,
        split_manifest=split_manifest,
        run_config=run_config,
        preprocessing_config=preprocessing_config,
        resolved_candidates=resolved_candidates,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
        registry=registry,
    )
