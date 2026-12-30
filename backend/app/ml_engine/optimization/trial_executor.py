"""Shared leakage-safe optimization trial executor built atop `ml_engine.training`."""

from collections.abc import Callable
import math
import time
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.optimization.common import TrialStatus
from app.ml_engine.optimization.config import EarlyStoppingConfig, OptimizationRunConfig
from app.ml_engine.optimization.early_stopping import (
    extract_early_stopping_outcome,
    resolve_early_stopping_plan,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.trainer import (
    fit_and_evaluate_partition,
    has_categorical_input_features,
    resolve_effective_features,
    train_single_classification_candidate,
)
from app.ml_engine.training.common import EvaluationSource, is_regression_problem
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.ml_engine.training.cross_validation import (
    MaterializedFold,
    _aggregate_fold_metrics,
    materialize_cv_folds,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError, TrainingError
from app.ml_engine.training.registry import ModelRegistry
from app.ml_engine.training.regression.target import validate_and_extract_regression_target
from app.ml_engine.training.regression.trainer import (
    fit_and_evaluate_regression_partition,
    train_single_regression_candidate,
)


def prepare_optimization_context(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    preprocessing_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Resolve immutable shared folds, features, and label/target context (strictly excluding test)."""
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    val_ids = [int(i) for i in split_manifest.get("validation_indices", [])]
    test_ids = [int(i) for i in split_manifest.get("test_indices", [])]
    test_set = set(test_ids)
    if set(train_ids) & test_set or set(val_ids) & test_set:
        raise TrainingCompatibilityError(
            "Split manifest overlaps held-out test indices; aborted to prevent leakage."
        )

    use_cv = bool(experiment_config.cross_validation.enabled)
    if not use_cv and len(val_ids) == 0:
        raise TrainingCompatibilityError(
            "Cross-validation is disabled and split has no validation partition. "
            "Held-out test data is never used for hyperparameter optimization."
        )

    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)
    is_reg = is_regression_problem(experiment_config.problem_type.value)

    label_manager: TargetLabelManager | None = None
    target_metadata: dict[str, Any] | None = None
    if is_reg:
        if experiment_config.imbalance.strategy != "none":
            raise TrainingCompatibilityError(
                f"Class imbalance strategy '{experiment_config.imbalance.strategy}' is not "
                "supported for regression optimization."
            )
        target_metadata = validate_and_extract_regression_target(
            df.iloc[train_ids][experiment_config.target_column],
            target_column=experiment_config.target_column,
            require_non_constant=True,
        ).to_metadata_dict()
        folds = materialize_cv_folds(df, experiment_config, split_manifest) if use_cv else []
    else:
        label_manager = TargetLabelManager(
            problem_type=experiment_config.problem_type.value,
            positive_label=experiment_config.metrics.positive_label,
        ).fit(df.iloc[train_ids][experiment_config.target_column])
        folds = (
            materialize_cv_folds(df, experiment_config, split_manifest, label_manager)
            if use_cv
            else []
        )

    prepared_folds: list[dict[str, Any]] = []
    for fold in folds:
        tr_ids = list(fold.train_row_ids)
        va_ids = list(fold.val_row_ids)
        X_tr_fold = df.iloc[tr_ids][selected_features]
        X_va_fold = df.iloc[va_ids][selected_features]
        if is_reg:
            y_tr_vals = validate_and_extract_regression_target(
                df.iloc[tr_ids][experiment_config.target_column],
                target_column=experiment_config.target_column,
                require_non_constant=True,
            ).values
            y_va_vals = validate_and_extract_regression_target(
                df.iloc[va_ids][experiment_config.target_column],
                target_column=experiment_config.target_column,
                require_non_constant=False,
                min_observations=1,
            ).values
        else:
            if label_manager is None:
                raise TrainingCompatibilityError(
                    "Classification context requires a fitted TargetLabelManager."
                )
            y_tr_vals = label_manager.transform(df.iloc[tr_ids][experiment_config.target_column])
            y_va_vals = label_manager.transform(df.iloc[va_ids][experiment_config.target_column])
        prepared_folds.append(
            {
                "fold_index": fold.fold_index,
                "train_count": len(tr_ids),
                "val_count": len(va_ids),
                "X_train": X_tr_fold,
                "y_train": y_tr_vals,
                "X_val": X_va_fold,
                "y_val": y_va_vals,
            }
        )

    return {
        "is_regression": is_reg,
        "use_cv": use_cv,
        "folds": folds,
        "prepared_folds": prepared_folds,
        "selected_features": selected_features,
        "has_categoricals": has_categorical_input_features(df, selected_features),
        "preprocessing_config": eff_prep,
        "label_manager": label_manager,
        "target_metadata": target_metadata,
        "train_row_count": len(train_ids),
        "validation_row_count": len(val_ids),
        "held_out_test_row_count": len(test_ids),
        "evaluation_source": (
            EvaluationSource.CROSS_VALIDATION.value
            if use_cv
            else EvaluationSource.VALIDATION_PARTITION.value
        ),
    }


def _evaluate_cv_trial(
    df: pd.DataFrame,
    *,
    context: dict[str, Any],
    experiment_config: ExperimentConfig,
    candidate: Any,
    target_transform: TargetTransformConfig,
    max_cpu_workers: int,
    early_stopping_cfg: EarlyStoppingConfig | None = None,
    cancel_check: Callable[[], bool] | None = None,
    step_prune_check: Callable[[int, float], tuple[bool, str | None]] | None = None,
    on_fold_complete: Callable[[int, int], None] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    folds: list[MaterializedFold] = context["folds"]
    is_reg: bool = context["is_regression"]
    selected_features: list[str] = context["selected_features"]
    eff_prep: PreprocessingConfig | None = context["preprocessing_config"]
    label_mgr: TargetLabelManager | None = context["label_manager"]
    primary_metric = experiment_config.metrics.primary_metric

    fold_results: list[dict[str, Any]] = []
    running_primary_scores: list[float] = []
    successful_folds = 0
    failed_folds = 0
    total_fit_sec = 0.0
    total_val_sec = 0.0
    all_warnings: list[str] = list(candidate.warnings)
    effective_params: dict[str, Any] = dict(candidate.hyperparameters)
    applied_adjustments: list[str] = []
    pruned = False
    pruning_reason: str | None = None
    cancelled = False
    es_cfg = early_stopping_cfg or EarlyStoppingConfig(enabled=False)
    es_summary: dict[str, Any] | None = None
    stopping_iters: list[int] = []

    prepared_folds: list[dict[str, Any]] = context.get("prepared_folds") or []
    for idx, fold in enumerate(folds):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break

        if idx < len(prepared_folds):
            cached = prepared_folds[idx]
            X_tr = cached["X_train"]
            X_va = cached["X_val"]
            y_tr_cached = cached["y_train"]
            y_va_cached = cached["y_val"]
            tr_count = cached["train_count"]
            va_count = cached["val_count"]
        else:
            tr_ids = list(fold.train_row_ids)
            va_ids = list(fold.val_row_ids)
            X_tr = df.iloc[tr_ids][selected_features]
            X_va = df.iloc[va_ids][selected_features]
            y_tr_cached = None
            y_va_cached = None
            tr_count = len(tr_ids)
            va_count = len(va_ids)

        es_plan = resolve_early_stopping_plan(
            candidate.model_id,
            es_cfg,
            experiment_config=experiment_config,
            train_fold_row_count=tr_count,
        )
        es_overrides = es_plan.estimator_overrides if es_plan.active else None

        try:
            if is_reg:
                if y_tr_cached is not None and y_va_cached is not None:
                    y_tr_arr = y_tr_cached.copy()
                    y_va_arr = y_va_cached.copy()
                else:
                    y_tr_arr = validate_and_extract_regression_target(
                        df.iloc[list(fold.train_row_ids)][experiment_config.target_column],
                        target_column=experiment_config.target_column,
                        require_non_constant=True,
                    ).values
                    y_va_arr = validate_and_extract_regression_target(
                        df.iloc[list(fold.val_row_ids)][experiment_config.target_column],
                        target_column=experiment_config.target_column,
                        require_non_constant=False,
                        min_observations=1,
                    ).values
                (
                    metrics_payload,
                    fitted_pipe,
                    eff_params,
                    adjustments,
                    fold_warnings,
                    fit_sec,
                    val_sec,
                    _y_pred,
                ) = fit_and_evaluate_regression_partition(
                    X_tr,
                    y_tr_arr,
                    X_va,
                    y_va_arr,
                    candidate=candidate,
                    experiment_config=experiment_config,
                    selected_features=selected_features,
                    preprocessing_config=eff_prep,
                    target_transform=target_transform,
                    max_cpu_workers=max_cpu_workers,
                    inside_parallel_cv=False,
                    preserve_pipeline=es_plan.active,
                    early_stopping_overrides=es_overrides,
                    registry=registry,
                )
                resamp_summary = None
            else:
                if label_mgr is None:
                    raise TrainingCompatibilityError(
                        "Classification trial requires a fitted TargetLabelManager."
                    )
                if y_tr_cached is not None and y_va_cached is not None:
                    y_tr = y_tr_cached.copy()
                    y_va = y_va_cached.copy()
                else:
                    y_tr = label_mgr.transform(
                        df.iloc[list(fold.train_row_ids)][experiment_config.target_column]
                    )
                    y_va = label_mgr.transform(
                        df.iloc[list(fold.val_row_ids)][experiment_config.target_column]
                    )
                (
                    metrics_payload,
                    fitted_pipe,
                    eff_params,
                    adjustments,
                    fold_warnings,
                    resamp_summary,
                    fit_sec,
                    val_sec,
                ) = fit_and_evaluate_partition(
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    candidate=candidate,
                    experiment_config=experiment_config,
                    label_manager=label_mgr,
                    selected_features=selected_features,
                    preprocessing_config=eff_prep,
                    has_categoricals=context["has_categoricals"],
                    max_cpu_workers=max_cpu_workers,
                    inside_parallel_cv=False,
                    preserve_pipeline=es_plan.active,
                    early_stopping_overrides=es_overrides,
                    registry=registry,
                )

            es_outcome = extract_early_stopping_outcome(
                fitted_pipe,
                model_id=candidate.model_id,
                plan=es_plan,
            )
            if es_outcome.get("stopping_iteration") is not None:
                stopping_iters.append(int(es_outcome["stopping_iteration"]))
            es_summary = es_outcome

            effective_params = eff_params
            if adjustments and not applied_adjustments:
                applied_adjustments = adjustments
            total_fit_sec += fit_sec
            total_val_sec += val_sec
            successful_folds += 1

            fold_results.append(
                {
                    "fold_index": fold.fold_index,
                    "status": "completed",
                    "train_rows": tr_count,
                    "val_rows": va_count,
                    "fit_duration_seconds": fit_sec,
                    "validation_duration_seconds": val_sec,
                    "metrics": metrics_payload,
                    "resampling_summary": resamp_summary,
                    "warnings": fold_warnings,
                    "error_message": None,
                }
            )
            for w in fold_warnings:
                if w not in all_warnings:
                    all_warnings.append(w)

            fold_primary = (metrics_payload or {}).get("values", {}).get(primary_metric)
            if fold_primary is not None and math.isfinite(float(fold_primary)):
                running_primary_scores.append(float(fold_primary))
                # Genuine intermediate pruning check on completed fold mean
                if step_prune_check is not None and (fold.fold_index + 1) < len(folds):
                    running_mean = float(np.mean(running_primary_scores))
                    should_prune, reason = step_prune_check(fold.fold_index + 1, running_mean)
                    if should_prune:
                        pruned = True
                        pruning_reason = reason or (
                            f"Pruned after fold {fold.fold_index + 1} with intermediate "
                            f"{primary_metric}={running_mean:.4f}."
                        )
                        break

        except (TrainingError, Exception) as exc:  # noqa: BLE001
            failed_folds += 1
            fold_results.append(
                {
                    "fold_index": fold.fold_index,
                    "status": "failed",
                    "train_rows": tr_count,
                    "val_rows": va_count,
                    "fit_duration_seconds": 0.0,
                    "validation_duration_seconds": 0.0,
                    "metrics": None,
                    "resampling_summary": None,
                    "warnings": [],
                    "error_message": str(exc),
                }
            )

        if on_fold_complete is not None:
            on_fold_complete(fold.fold_index + 1, len(folds))

    aggregated = _aggregate_fold_metrics(fold_results)
    primary_agg = aggregated.get(primary_metric, {})
    primary_mean = primary_agg.get("mean")
    primary_std = primary_agg.get("std")
    total_sec = round(time.perf_counter() - t0, 4)

    if cancelled:
        status = TrialStatus.CANCELLED.value
        eligible = False
        ineligible_reason = "Trial cancelled before completing all folds."
        error_code = "Cancelled"
        error_msg = ineligible_reason
    elif pruned:
        status = TrialStatus.PRUNED.value
        eligible = False
        ineligible_reason = pruning_reason
        error_code = None
        error_msg = None
    elif successful_folds == 0:
        status = TrialStatus.FAILED.value
        eligible = False
        ineligible_reason = "All cross-validation folds failed."
        error_code = "TrialFoldError"
        error_msg = next(
            (f["error_message"] for f in fold_results if f["error_message"]),
            ineligible_reason,
        )
    elif failed_folds > 0:
        status = TrialStatus.FAILED.value
        eligible = False
        ineligible_reason = (
            f"Incomplete cross-validation ({failed_folds} of {len(folds)} fold(s) failed); "
            "excluded from optimization ranking."
        )
        error_code = "IncompleteCrossValidation"
        error_msg = next(
            (f["error_message"] for f in fold_results if f["error_message"]),
            ineligible_reason,
        )
    elif primary_mean is None:
        status = TrialStatus.FAILED.value
        eligible = False
        ineligible_reason = (
            f"Primary metric '{primary_metric}' was unavailable across validation folds."
        )
        error_code = "PrimaryMetricUnavailable"
        error_msg = ineligible_reason
    else:
        status = TrialStatus.COMPLETED.value
        eligible = True
        ineligible_reason = None
        error_code = None
        error_msg = None

    if es_summary is not None and stopping_iters:
        es_summary = {
            **es_summary,
            "stopping_iteration": int(round(float(np.mean(stopping_iters)))),
            "fold_stopping_iterations": stopping_iters,
        }

    return {
        "status": status,
        "evaluation_source": EvaluationSource.CROSS_VALIDATION.value,
        "primary_metric_name": primary_metric,
        "primary_metric_value": primary_mean,
        "primary_metric_std": primary_std,
        "eligible_for_ranking": eligible,
        "ineligibility_reason": ineligible_reason,
        "total_folds": len(folds),
        "successful_folds": successful_folds,
        "failed_folds": failed_folds,
        "aggregated_metrics": aggregated,
        "fold_results": fold_results,
        "effective_hyperparameters": effective_params,
        "applied_adjustments": applied_adjustments,
        "warnings": all_warnings,
        "error_code": error_code,
        "error_message": error_msg,
        "pruning_reason": pruning_reason,
        "early_stopping_info": es_summary,
        "fit_duration_seconds": round(total_fit_sec, 4),
        "validation_duration_seconds": round(total_val_sec, 4),
        "total_duration_seconds": total_sec,
    }


def execute_optimization_trial(
    df: pd.DataFrame,
    *,
    trial_number: int,
    model_id: str,
    hyperparameters: dict[str, Any],
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    context: dict[str, Any],
    run_config: OptimizationRunConfig,
    is_baseline: bool = False,
    is_default_reference: bool = False,
    early_stopping_info: dict[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    step_prune_check: Callable[[int, float], tuple[bool, str | None]] | None = None,
    on_fold_complete: Callable[[int, int], None] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Validate and execute one reproducible optimization trial without persisting model binaries."""
    t0 = time.perf_counter()
    primary_metric = experiment_config.metrics.primary_metric
    spec = registry.get(model_id)

    try:
        resolved = validate_candidate_config(
            CandidateModelConfig(
                model_id=model_id,
                hyperparameters=dict(hyperparameters),
                random_state=run_config.random_state,
            ),
            problem_type=experiment_config.problem_type.value,
            default_random_state=run_config.random_state,
            primary_metric=primary_metric,
            registry=registry,
        )
    except (TrainingError, Exception) as exc:  # noqa: BLE001
        return {
            "trial_number": trial_number,
            "model_id": model_id,
            "display_name": spec.display_name,
            "is_baseline": is_baseline,
            "is_default_reference": is_default_reference,
            "hyperparameters": dict(hyperparameters),
            "effective_hyperparameters": dict(hyperparameters),
            "status": TrialStatus.FAILED.value,
            "evaluation_source": context["evaluation_source"],
            "primary_metric_name": primary_metric,
            "primary_metric_value": None,
            "primary_metric_std": None,
            "eligible_for_ranking": False,
            "ineligibility_reason": str(exc),
            "total_folds": len(context["folds"]),
            "successful_folds": 0,
            "failed_folds": 0,
            "aggregated_metrics": {},
            "fold_results": [],
            "applied_adjustments": [],
            "warnings": [],
            "early_stopping_info": early_stopping_info,
            "pruning_reason": None,
            "error_code": exc.__class__.__name__,
            "error_message": str(exc),
            "fit_duration_seconds": 0.0,
            "validation_duration_seconds": 0.0,
            "total_duration_seconds": round(time.perf_counter() - t0, 4),
        }

    if context["use_cv"]:
        res = _evaluate_cv_trial(
            df,
            context=context,
            experiment_config=experiment_config,
            candidate=resolved,
            target_transform=run_config.target_transform,
            max_cpu_workers=run_config.max_cpu_workers,
            early_stopping_cfg=run_config.early_stopping,
            cancel_check=cancel_check,
            step_prune_check=step_prune_check,
            on_fold_complete=on_fold_complete,
            registry=registry,
        )
    else:
        if context["is_regression"]:
            outcome = train_single_regression_candidate(
                df,
                experiment_config=experiment_config,
                split_manifest=split_manifest,
                candidate=resolved,
                preprocessing_config=context["preprocessing_config"],
                target_transform=run_config.target_transform,
                max_cpu_workers=run_config.max_cpu_workers,
                preserve_fitted_pipeline=False,
                registry=registry,
            )
        else:
            outcome = train_single_classification_candidate(
                df,
                experiment_config=experiment_config,
                split_manifest=split_manifest,
                candidate=resolved,
                preprocessing_config=context["preprocessing_config"],
                max_cpu_workers=run_config.max_cpu_workers,
                preserve_fitted_pipeline=False,
                registry=registry,
            )
        val_map = (outcome.metrics or {}).get("values") or {}
        aggregated = {
            k: {
                "mean": v,
                "std": None,
                "min": v,
                "max": v,
                "n_valid_folds": 1 if v is not None else 0,
            }
            for k, v in val_map.items()
        }
        completed = outcome.status == "completed" and outcome.primary_metric_value is not None
        res = {
            "status": TrialStatus.COMPLETED.value if completed else TrialStatus.FAILED.value,
            "evaluation_source": EvaluationSource.VALIDATION_PARTITION.value,
            "primary_metric_name": primary_metric,
            "primary_metric_value": outcome.primary_metric_value,
            "primary_metric_std": None,
            "eligible_for_ranking": completed,
            "ineligibility_reason": None if completed else (outcome.error_message or "Failed."),
            "total_folds": 0,
            "successful_folds": 0,
            "failed_folds": 0,
            "aggregated_metrics": aggregated,
            "fold_results": [],
            "effective_hyperparameters": outcome.effective_hyperparameters,
            "applied_adjustments": outcome.applied_adjustments,
            "warnings": outcome.warnings,
            "error_code": outcome.error_code,
            "error_message": outcome.error_message,
            "pruning_reason": None,
            "fit_duration_seconds": outcome.fit_duration_seconds,
            "validation_duration_seconds": outcome.validation_duration_seconds,
            "total_duration_seconds": outcome.total_duration_seconds,
        }

    resolved_es_info = res.pop("early_stopping_info", early_stopping_info)
    return {
        "trial_number": trial_number,
        "model_id": model_id,
        "display_name": spec.display_name,
        "is_baseline": is_baseline,
        "is_default_reference": is_default_reference,
        "hyperparameters": dict(hyperparameters),
        "early_stopping_info": resolved_es_info,
        **res,
    }
