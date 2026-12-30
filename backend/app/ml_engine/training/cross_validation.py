"""Leakage-safe supervised cross-validation strictly inside the training partition."""

from collections.abc import Callable
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.experiments.cross_validation import build_cv_splitter
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.trainer import (
    fit_and_evaluate_partition,
    has_categorical_input_features,
    resolve_effective_features,
)
from app.ml_engine.training.common import (
    CandidateStatus,
    EvaluationSource,
    is_regression_problem,
)
from app.ml_engine.training.configuration import ResolvedCandidateConfig, TargetTransformConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError, TrainingError
from app.ml_engine.training.registry import ModelRegistry
from app.ml_engine.training.regression.target import validate_and_extract_regression_target
from app.ml_engine.training.regression.trainer import fit_and_evaluate_regression_partition

_STRATIFIED_CV_STRATEGIES = frozenset(
    {"stratified_kfold", "repeated_stratified_kfold", "stratified_group_kfold"}
)


@dataclass(frozen=True)
class MaterializedFold:
    """One deterministic CV fold referencing original 0-based dataset row indices."""

    fold_index: int
    train_row_ids: tuple[int, ...]
    val_row_ids: tuple[int, ...]


def materialize_cv_folds(
    df: pd.DataFrame,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    label_manager: TargetLabelManager | None = None,
) -> list[MaterializedFold]:
    """Compute shared deterministic CV fold memberships strictly within `train_indices`."""
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    test_id_set = {int(i) for i in split_manifest.get("test_indices", [])}
    if len(train_ids) < 2:
        raise TrainingCompatibilityError("Split manifest has fewer than 2 training rows for CV.")

    cv_cfg = experiment_config.cross_validation
    problem_type = experiment_config.problem_type.value
    is_reg = is_regression_problem(problem_type)

    if is_reg and cv_cfg.strategy in _STRATIFIED_CV_STRATEGIES:
        raise TrainingCompatibilityError(
            f"CV strategy '{cv_cfg.strategy}' is not supported for continuous regression targets. "
            "Use 'kfold', 'repeated_kfold', 'group_kfold', or 'time_series_split' instead; "
            "regression targets are never silently binned."
        )

    splitter = build_cv_splitter(cv_cfg)
    if splitter is None:
        raise TrainingCompatibilityError(
            "Cross-validation is disabled in experiment configuration."
        )

    train_pos = np.asarray(train_ids, dtype=int)
    X_dummy = np.zeros((len(train_pos), 1), dtype=float)
    y_for_split: np.ndarray | None
    if is_reg:
        y_for_split = None
    else:
        if label_manager is None:
            raise TrainingCompatibilityError(
                "Classification cross-validation requires a fitted TargetLabelManager."
            )
        y_for_split = label_manager.transform(df.iloc[train_pos][experiment_config.target_column])

    split_kwargs: dict[str, Any] = {}
    if cv_cfg.strategy in ("group_kfold", "stratified_group_kfold"):
        gcol = experiment_config.split.group_column
        if not gcol or gcol not in df.columns:
            raise TrainingCompatibilityError(
                f"CV strategy '{cv_cfg.strategy}' requires a valid group_column in split config."
            )
        split_kwargs["groups"] = df.iloc[train_pos][gcol].to_numpy()

    folds: list[MaterializedFold] = []
    try:
        for fold_idx, (tr_rel, va_rel) in enumerate(
            splitter.split(X_dummy, y_for_split, **split_kwargs)
        ):
            tr_orig = tuple(int(train_pos[i]) for i in tr_rel)
            va_orig = tuple(int(train_pos[i]) for i in va_rel)
            if set(tr_orig) & test_id_set or set(va_orig) & test_id_set:
                raise TrainingCompatibilityError(
                    "Cross-validation fold leaked held-out test row indices."
                )
            if set(tr_orig) & set(va_orig):
                raise TrainingCompatibilityError(
                    f"Cross-validation fold {fold_idx} has overlapping train and validation rows."
                )
            folds.append(
                MaterializedFold(
                    fold_index=fold_idx,
                    train_row_ids=tr_orig,
                    val_row_ids=va_orig,
                )
            )
    except TrainingCompatibilityError:
        raise
    except Exception as exc:
        raise TrainingCompatibilityError(f"Unable to generate CV folds: {exc}") from exc

    if not folds:
        raise TrainingCompatibilityError("Cross-validation splitter produced zero folds.")
    return folds


def _aggregate_fold_metrics(fold_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate numeric validation metrics across successful folds (mean, std, min, max)."""
    metric_buckets: dict[str, list[float]] = {}
    for fr in fold_results:
        if fr["status"] != "completed" or not fr.get("metrics"):
            continue
        for m_name, val in fr["metrics"]["values"].items():
            metric_buckets.setdefault(m_name, [])
            if val is not None and math.isfinite(float(val)):
                metric_buckets[m_name].append(float(val))

    summary: dict[str, dict[str, Any]] = {}
    for m_name, vals in metric_buckets.items():
        if not vals:
            summary[m_name] = {
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "n_valid_folds": 0,
            }
        else:
            arr = np.asarray(vals, dtype=float)
            std_val = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
            summary[m_name] = {
                "mean": round(float(np.mean(arr)), 6),
                "std": round(std_val, 6),
                "min": round(float(np.min(arr)), 6),
                "max": round(float(np.max(arr)), 6),
                "n_valid_folds": len(vals),
            }
    return summary


def run_classification_cross_validation(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    folds: list[MaterializedFold],
    candidate: ResolvedCandidateConfig,
    label_manager: TargetLabelManager,
    preprocessing_config: PreprocessingConfig | None = None,
    max_cpu_workers: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_fold_complete: Callable[[int, int], None] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Execute leakage-safe classification CV using shared deterministic fold memberships.

    Every fold creates a fresh preprocessor, applies training-only resampling strictly on
    that fold's training rows, and fits a fresh estimator. Failed folds are recorded
    explicitly; incomplete CV marks the candidate ineligible for primary ranking.
    """
    t0 = time.perf_counter()
    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)
    has_cats = has_categorical_input_features(df, selected_features)
    primary_metric = experiment_config.metrics.primary_metric

    fold_results: list[dict[str, Any]] = []
    successful_folds = 0
    failed_folds = 0
    total_fit_sec = 0.0
    total_val_sec = 0.0
    all_warnings: list[str] = list(candidate.warnings)
    effective_params: dict[str, Any] = dict(candidate.hyperparameters)
    applied_adjustments: list[str] = []
    cancelled = False

    for fold in folds:
        if cancel_check is not None and cancel_check():
            cancelled = True
            break

        tr_ids = list(fold.train_row_ids)
        va_ids = list(fold.val_row_ids)
        X_tr = df.iloc[tr_ids][selected_features]
        y_tr = label_manager.transform(df.iloc[tr_ids][experiment_config.target_column])
        X_va = df.iloc[va_ids][selected_features]
        y_va = label_manager.transform(df.iloc[va_ids][experiment_config.target_column])

        try:
            (
                metrics_payload,
                _pipe,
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
                label_manager=label_manager,
                selected_features=selected_features,
                preprocessing_config=eff_prep,
                has_categoricals=has_cats,
                max_cpu_workers=max_cpu_workers,
                inside_parallel_cv=False,
                preserve_pipeline=False,
                registry=registry,
            )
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
                    "train_rows": len(tr_ids),
                    "val_rows": len(va_ids),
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
        except (TrainingError, Exception) as exc:  # noqa: BLE001
            failed_folds += 1
            fold_results.append(
                {
                    "fold_index": fold.fold_index,
                    "status": "failed",
                    "train_rows": len(tr_ids),
                    "val_rows": len(va_ids),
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

    if cancelled:
        return {
            "model_id": candidate.model_id,
            "display_name": candidate.display_name,
            "label": candidate.label,
            "is_baseline": candidate.is_baseline,
            "status": CandidateStatus.CANCELLED.value,
            "evaluation_source": EvaluationSource.CROSS_VALIDATION.value,
            "primary_metric_name": primary_metric,
            "primary_metric_value": None,
            "primary_metric_std": None,
            "eligible_for_ranking": False,
            "ineligibility_reason": "Training run was cancelled before cross-validation completed.",
            "cv_strategy": experiment_config.cross_validation.strategy,
            "total_folds": len(folds),
            "successful_folds": successful_folds,
            "failed_folds": failed_folds,
            "aggregated_metrics": {},
            "fold_results": fold_results,
            "effective_hyperparameters": effective_params,
            "applied_adjustments": applied_adjustments,
            "warnings": all_warnings,
            "error_code": "Cancelled",
            "error_message": "Candidate cancelled during cross-validation.",
            "fit_duration_seconds": round(total_fit_sec, 4),
            "validation_duration_seconds": round(total_val_sec, 4),
            "total_duration_seconds": round(time.perf_counter() - t0, 4),
            "label_mapping": label_manager.to_dict(),
        }

    aggregated = _aggregate_fold_metrics(fold_results)
    primary_agg = aggregated.get(primary_metric, {})
    primary_mean = primary_agg.get("mean")
    primary_std = primary_agg.get("std")

    if successful_folds == 0:
        status = CandidateStatus.FAILED.value
        eligible = False
        ineligible_reason = "All cross-validation folds failed."
        first_err = next(
            (f["error_message"] for f in fold_results if f["error_message"]), "All folds failed."
        )
    elif failed_folds > 0:
        status = CandidateStatus.FAILED.value
        eligible = False
        ineligible_reason = (
            f"Incomplete cross-validation ({failed_folds} of {len(folds)} fold(s) failed); "
            "incomplete CV candidates are excluded from primary ranking."
        )
        first_err = next(
            (f["error_message"] for f in fold_results if f["error_message"]), ineligible_reason
        )
        all_warnings.append(ineligible_reason)
    elif primary_mean is None:
        status = CandidateStatus.COMPLETED.value
        eligible = False
        ineligible_reason = (
            f"Primary metric '{primary_metric}' was unavailable across cross-validation folds."
        )
        first_err = None
        all_warnings.append(ineligible_reason)
    else:
        status = CandidateStatus.COMPLETED.value
        eligible = True
        ineligible_reason = None
        first_err = None

    return {
        "model_id": candidate.model_id,
        "display_name": candidate.display_name,
        "label": candidate.label,
        "is_baseline": candidate.is_baseline,
        "status": status,
        "evaluation_source": EvaluationSource.CROSS_VALIDATION.value,
        "primary_metric_name": primary_metric,
        "primary_metric_value": primary_mean,
        "primary_metric_std": primary_std,
        "eligible_for_ranking": eligible,
        "ineligibility_reason": ineligible_reason,
        "cv_strategy": experiment_config.cross_validation.strategy,
        "total_folds": len(folds),
        "successful_folds": successful_folds,
        "failed_folds": failed_folds,
        "aggregated_metrics": aggregated,
        "fold_results": fold_results,
        "effective_hyperparameters": effective_params,
        "applied_adjustments": applied_adjustments,
        "warnings": all_warnings,
        "error_code": "CrossValidationFoldError" if first_err else None,
        "error_message": first_err,
        "fit_duration_seconds": round(total_fit_sec, 4),
        "validation_duration_seconds": round(total_val_sec, 4),
        "total_duration_seconds": round(time.perf_counter() - t0, 4),
        "label_mapping": label_manager.to_dict(),
    }


def run_regression_cross_validation(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    folds: list[MaterializedFold],
    candidate: ResolvedCandidateConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    target_transform: TargetTransformConfig | None = None,
    max_cpu_workers: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_fold_complete: Callable[[int, int], None] | None = None,
    collect_oof: bool = False,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Execute leakage-safe regression CV using shared deterministic fold memberships.

    Every fold instantiates a fresh preprocessor, fits any optional target transform
    strictly on that fold's training rows, inverse-transforms validation predictions back
    to original target units, and records failed folds explicitly.
    """
    if experiment_config.problem_type.value != ProblemType.REGRESSION.value:
        raise TrainingCompatibilityError(
            "Regression cross-validation requires problem_type='regression', "
            f"got '{experiment_config.problem_type.value}'."
        )
    if experiment_config.imbalance.strategy != "none":
        raise TrainingCompatibilityError(
            f"Class imbalance strategy '{experiment_config.imbalance.strategy}' is not supported "
            "for regression cross-validation."
        )

    t0 = time.perf_counter()
    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)
    primary_metric = experiment_config.metrics.primary_metric
    t_cfg = target_transform or TargetTransformConfig(method="none")

    dev_indices = sorted(
        {idx for fold in folds for idx in (*fold.train_row_ids, *fold.val_row_ids)}
    )
    target_meta = validate_and_extract_regression_target(
        df.iloc[dev_indices][experiment_config.target_column],
        target_column=experiment_config.target_column,
        require_non_constant=True,
    ).to_metadata_dict()

    fold_results: list[dict[str, Any]] = []
    oof_folds: list[dict[str, Any]] = []
    successful_folds = 0
    failed_folds = 0
    total_fit_sec = 0.0
    total_val_sec = 0.0
    all_warnings: list[str] = list(candidate.warnings)
    effective_params: dict[str, Any] = dict(candidate.hyperparameters)
    applied_adjustments: list[str] = []
    cancelled = False

    for fold in folds:
        if cancel_check is not None and cancel_check():
            cancelled = True
            break

        tr_ids = list(fold.train_row_ids)
        va_ids = list(fold.val_row_ids)
        X_tr = df.iloc[tr_ids][selected_features]
        X_va = df.iloc[va_ids][selected_features]

        try:
            y_tr_info = validate_and_extract_regression_target(
                df.iloc[tr_ids][experiment_config.target_column],
                target_column=experiment_config.target_column,
                require_non_constant=True,
            )
            y_va_info = validate_and_extract_regression_target(
                df.iloc[va_ids][experiment_config.target_column],
                target_column=experiment_config.target_column,
                require_non_constant=False,
                min_observations=1,
            )
            (
                metrics_payload,
                _pipe,
                eff_params,
                adjustments,
                fold_warnings,
                fit_sec,
                val_sec,
                y_pred_val,
            ) = fit_and_evaluate_regression_partition(
                X_tr,
                y_tr_info.values,
                X_va,
                y_va_info.values,
                candidate=candidate,
                experiment_config=experiment_config,
                selected_features=selected_features,
                preprocessing_config=eff_prep,
                target_transform=t_cfg,
                max_cpu_workers=max_cpu_workers,
                inside_parallel_cv=False,
                preserve_pipeline=False,
                registry=registry,
            )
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
                    "train_rows": len(tr_ids),
                    "val_rows": len(va_ids),
                    "fit_duration_seconds": fit_sec,
                    "validation_duration_seconds": val_sec,
                    "metrics": metrics_payload,
                    "resampling_summary": None,
                    "warnings": fold_warnings,
                    "error_message": None,
                }
            )
            if collect_oof and y_pred_val is not None:
                oof_folds.append(
                    {
                        "fold_index": fold.fold_index,
                        "val_row_ids": va_ids,
                        "y_true": y_va_info.values,
                        "y_pred": y_pred_val,
                    }
                )
            for w in fold_warnings:
                if w not in all_warnings:
                    all_warnings.append(w)
        except (TrainingError, Exception) as exc:  # noqa: BLE001
            failed_folds += 1
            fold_results.append(
                {
                    "fold_index": fold.fold_index,
                    "status": "failed",
                    "train_rows": len(tr_ids),
                    "val_rows": len(va_ids),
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

    if cancelled:
        out: dict[str, Any] = {
            "model_id": candidate.model_id,
            "display_name": candidate.display_name,
            "label": candidate.label,
            "is_baseline": candidate.is_baseline,
            "status": CandidateStatus.CANCELLED.value,
            "evaluation_source": EvaluationSource.CROSS_VALIDATION.value,
            "primary_metric_name": primary_metric,
            "primary_metric_value": None,
            "primary_metric_std": None,
            "eligible_for_ranking": False,
            "ineligibility_reason": "Training run was cancelled before cross-validation completed.",
            "cv_strategy": experiment_config.cross_validation.strategy,
            "total_folds": len(folds),
            "successful_folds": successful_folds,
            "failed_folds": failed_folds,
            "aggregated_metrics": {},
            "fold_results": fold_results,
            "effective_hyperparameters": effective_params,
            "applied_adjustments": applied_adjustments,
            "warnings": all_warnings,
            "error_code": "Cancelled",
            "error_message": "Candidate cancelled during cross-validation.",
            "fit_duration_seconds": round(total_fit_sec, 4),
            "validation_duration_seconds": round(total_val_sec, 4),
            "total_duration_seconds": round(time.perf_counter() - t0, 4),
            "target_metadata": target_meta,
            "target_transform_method": t_cfg.method,
        }
        if collect_oof:
            out["_oof_folds"] = oof_folds
        return out

    aggregated = _aggregate_fold_metrics(fold_results)
    primary_agg = aggregated.get(primary_metric, {})
    primary_mean = primary_agg.get("mean")
    primary_std = primary_agg.get("std")

    if successful_folds == 0:
        status = CandidateStatus.FAILED.value
        eligible = False
        ineligible_reason = "All cross-validation folds failed."
        first_err = next(
            (f["error_message"] for f in fold_results if f["error_message"]), "All folds failed."
        )
    elif failed_folds > 0:
        status = CandidateStatus.FAILED.value
        eligible = False
        ineligible_reason = (
            f"Incomplete cross-validation ({failed_folds} of {len(folds)} fold(s) failed); "
            "incomplete CV candidates are excluded from primary ranking."
        )
        first_err = next(
            (f["error_message"] for f in fold_results if f["error_message"]), ineligible_reason
        )
        all_warnings.append(ineligible_reason)
    elif primary_mean is None:
        status = CandidateStatus.COMPLETED.value
        eligible = False
        ineligible_reason = (
            f"Primary metric '{primary_metric}' was unavailable across cross-validation folds."
        )
        first_err = None
        all_warnings.append(ineligible_reason)
    else:
        status = CandidateStatus.COMPLETED.value
        eligible = True
        ineligible_reason = None
        first_err = None

    result: dict[str, Any] = {
        "model_id": candidate.model_id,
        "display_name": candidate.display_name,
        "label": candidate.label,
        "is_baseline": candidate.is_baseline,
        "status": status,
        "evaluation_source": EvaluationSource.CROSS_VALIDATION.value,
        "primary_metric_name": primary_metric,
        "primary_metric_value": primary_mean,
        "primary_metric_std": primary_std,
        "eligible_for_ranking": eligible,
        "ineligibility_reason": ineligible_reason,
        "cv_strategy": experiment_config.cross_validation.strategy,
        "total_folds": len(folds),
        "successful_folds": successful_folds,
        "failed_folds": failed_folds,
        "aggregated_metrics": aggregated,
        "fold_results": fold_results,
        "effective_hyperparameters": effective_params,
        "applied_adjustments": applied_adjustments,
        "warnings": all_warnings,
        "error_code": "CrossValidationFoldError" if first_err else None,
        "error_message": first_err,
        "fit_duration_seconds": round(total_fit_sec, 4),
        "validation_duration_seconds": round(total_val_sec, 4),
        "total_duration_seconds": round(time.perf_counter() - t0, 4),
        "target_metadata": target_meta,
        "target_transform_method": t_cfg.method,
    }
    if collect_oof:
        result["_oof_folds"] = oof_folds
    return result
