"""Direction-aware candidate comparison and leakage-safe final development refitting."""

from dataclasses import dataclass
import math
import time
from typing import Any

import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.classification.trainer import (
    fit_and_evaluate_partition,
    has_categorical_input_features,
    resolve_effective_features,
)
from app.ml_engine.training.common import CandidateStatus, is_regression_problem
from app.ml_engine.training.configuration import ResolvedCandidateConfig, TargetTransformConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.registry import ModelRegistry
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.ml_engine.training.regression.target import validate_and_extract_regression_target
from app.ml_engine.training.regression.trainer import fit_and_evaluate_regression_partition

RANKING_GOVERNANCE_NOTE = (
    "Candidate rankings reflect cross-validation or validation-partition performance only. "
    "Held-out test data is never used for candidate ranking and remains reserved for explicit "
    "final evaluation."
)


def rank_candidates(
    candidates: list[dict[str, Any]],
    *,
    primary_metric: str,
) -> dict[str, Any]:
    """Rank eligible supervised candidates by the configured primary validation metric.

    Automatically respects metric optimization direction (`minimize` for error metrics
    such as RMSE/MAE/MSE/MAPE/SMAPE/MSLE/RMSLE/Median AE, `maximize` for R2/Explained
    Variance and classification metrics). Preserves negative R2 values transparently.
    """
    spec = METRICS_REGISTRY.get(primary_metric)
    direction = spec.direction if spec is not None else "maximize"
    maximize = direction == "maximize"

    eligible_indices: list[int] = []
    ineligible_indices: list[int] = []
    baseline_score: float | None = None

    for idx, cand in enumerate(candidates):
        val = cand.get("primary_metric_value")
        is_ok = (
            cand.get("status") == CandidateStatus.COMPLETED.value
            and bool(cand.get("eligible_for_ranking", False))
            and val is not None
            and math.isfinite(float(val))
        )
        if cand.get("is_baseline") and val is not None and math.isfinite(float(val)):
            baseline_score = float(val)
        if is_ok:
            eligible_indices.append(idx)
        else:
            ineligible_indices.append(idx)

    def _sort_key(idx: int) -> tuple[float, float, float]:
        cand = candidates[idx]
        score = float(cand["primary_metric_value"])
        primary_key = -score if maximize else score
        std_val = cand.get("primary_metric_std")
        std_key = float(std_val) if std_val is not None and math.isfinite(float(std_val)) else 0.0
        dur_key = float(cand.get("total_duration_seconds") or 0.0)
        return (primary_key, std_key, dur_key)

    ordered_eligible = sorted(eligible_indices, key=_sort_key)

    rank_by_idx: dict[int, int | None] = {idx: None for idx in ineligible_indices}
    for rank_pos, idx in enumerate(ordered_eligible, start=1):
        rank_by_idx[idx] = rank_pos

    top_eligible_non_baseline_idx = next(
        (idx for idx in ordered_eligible if not candidates[idx].get("is_baseline")),
        None,
    )
    top_overall_idx = ordered_eligible[0] if ordered_eligible else None

    beats_baseline: bool | None = None
    if top_eligible_non_baseline_idx is not None and baseline_score is not None:
        top_score = float(candidates[top_eligible_non_baseline_idx]["primary_metric_value"])
        beats_baseline = top_score > baseline_score if maximize else top_score < baseline_score

    ranked_entries: list[dict[str, Any]] = []
    for idx in [*ordered_eligible, *ineligible_indices]:
        cand = dict(candidates[idx])
        cand["rank"] = rank_by_idx[idx]
        ranked_entries.append(cand)

    return {
        "primary_metric": primary_metric,
        "direction": direction,
        "eligible_count": len(ordered_eligible),
        "ineligible_count": len(ineligible_indices),
        "top_eligible_index": top_eligible_non_baseline_idx,
        "top_overall_index": top_overall_idx,
        "top_eligible_model_id": (
            candidates[top_eligible_non_baseline_idx]["model_id"]
            if top_eligible_non_baseline_idx is not None
            else None
        ),
        "top_eligible_label": (
            candidates[top_eligible_non_baseline_idx]["label"]
            if top_eligible_non_baseline_idx is not None
            else None
        ),
        "baseline_primary_score": baseline_score,
        "top_model_beats_baseline": beats_baseline,
        "governance_note": RANKING_GOVERNANCE_NOTE,
        "ranked_candidates": ranked_entries,
    }


@dataclass
class RefitResult:
    """Fitted final development pipeline ready for internal artifact persistence."""

    model_id: str
    display_name: str
    label: str
    fitted_pipeline: ClassificationTrainingPipeline
    label_manager: TargetLabelManager
    refit_partitions_used: list[str]
    refit_row_count: int
    held_out_test_row_count: int
    effective_hyperparameters: dict[str, Any]
    applied_adjustments: list[str]
    resampling_summary: dict[str, Any] | None
    warnings: list[str]
    fit_duration_seconds: float
    input_features: list[str]
    output_features: list[str]
    label_mapping: dict[str, Any]


def refit_selected_classification_candidate(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    candidate: ResolvedCandidateConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    include_validation_in_refit: bool = False,
    max_cpu_workers: int | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> RefitResult:
    """Refit a selected candidate on permitted development data only (NEVER held-out test)."""
    t0 = time.perf_counter()
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    val_ids = [int(i) for i in split_manifest.get("validation_indices", [])]
    test_ids = [int(i) for i in split_manifest.get("test_indices", [])]
    test_id_set = set(test_ids)

    if include_validation_in_refit and val_ids:
        dev_ids = [*train_ids, *val_ids]
        partitions_used = ["train", "validation"]
    else:
        dev_ids = list(train_ids)
        partitions_used = ["train"]

    if set(dev_ids) & test_id_set:
        raise TrainingCompatibilityError(
            "Refit partition overlaps held-out test indices; aborted to prevent test leakage."
        )
    if len(dev_ids) < 2:
        raise TrainingCompatibilityError("Insufficient development rows to refit selected model.")

    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)
    has_cats = has_categorical_input_features(df, selected_features)

    label_mgr = TargetLabelManager(
        problem_type=experiment_config.problem_type.value,
        positive_label=experiment_config.metrics.positive_label,
    ).fit(df.iloc[dev_ids][experiment_config.target_column])

    X_dev = df.iloc[dev_ids][selected_features]
    y_dev_enc = label_mgr.transform(df.iloc[dev_ids][experiment_config.target_column])

    (
        _metrics,
        fitted_pipe,
        eff_params,
        adjustments,
        warnings,
        resamp_summary,
        _fit_sec,
        _val_sec,
    ) = fit_and_evaluate_partition(
        X_dev,
        y_dev_enc,
        None,
        None,
        candidate=candidate,
        experiment_config=experiment_config,
        label_manager=label_mgr,
        selected_features=selected_features,
        preprocessing_config=eff_prep,
        has_categoricals=has_cats,
        max_cpu_workers=max_cpu_workers,
        preserve_pipeline=True,
        registry=registry,
    )
    if fitted_pipe is None:
        raise TrainingCompatibilityError("Refit did not produce a fitted pipeline.")

    return RefitResult(
        model_id=candidate.model_id,
        display_name=candidate.display_name,
        label=candidate.label,
        fitted_pipeline=fitted_pipe,
        label_manager=label_mgr,
        refit_partitions_used=partitions_used,
        refit_row_count=len(dev_ids),
        held_out_test_row_count=len(test_ids),
        effective_hyperparameters=eff_params,
        applied_adjustments=adjustments,
        resampling_summary=resamp_summary,
        warnings=warnings,
        fit_duration_seconds=round(time.perf_counter() - t0, 4),
        input_features=list(fitted_pipe.input_features_),
        output_features=list(fitted_pipe.output_features_),
        label_mapping=label_mgr.to_dict(),
    )


# Backward-compatible alias for Milestone 6 callers.
rank_classification_candidates = rank_candidates


@dataclass
class RegressionRefitResult:
    """Fitted final development regression pipeline ready for internal artifact persistence."""

    model_id: str
    display_name: str
    label: str
    fitted_pipeline: RegressionTrainingPipeline
    refit_partitions_used: list[str]
    refit_row_count: int
    held_out_test_row_count: int
    effective_hyperparameters: dict[str, Any]
    applied_adjustments: list[str]
    warnings: list[str]
    fit_duration_seconds: float
    input_features: list[str]
    output_features: list[str]
    target_metadata: dict[str, Any]
    target_transform_method: str = "none"


def refit_selected_regression_candidate(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    candidate: ResolvedCandidateConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    target_transform: TargetTransformConfig | None = None,
    include_validation_in_refit: bool = False,
    max_cpu_workers: int | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> RegressionRefitResult:
    """Refit a selected regression candidate on permitted development data only (NEVER test)."""
    if experiment_config.problem_type.value != ProblemType.REGRESSION.value:
        raise TrainingCompatibilityError(
            "Regression refit requires problem_type='regression', "
            f"got '{experiment_config.problem_type.value}'."
        )
    if experiment_config.imbalance.strategy != "none":
        raise TrainingCompatibilityError(
            f"Class imbalance strategy '{experiment_config.imbalance.strategy}' is not supported "
            "for regression refit."
        )

    t0 = time.perf_counter()
    train_ids = [int(i) for i in split_manifest.get("train_indices", [])]
    val_ids = [int(i) for i in split_manifest.get("validation_indices", [])]
    test_ids = [int(i) for i in split_manifest.get("test_indices", [])]
    test_id_set = set(test_ids)

    if include_validation_in_refit and val_ids:
        dev_ids = [*train_ids, *val_ids]
        partitions_used = ["train", "validation"]
    else:
        dev_ids = list(train_ids)
        partitions_used = ["train"]

    if set(dev_ids) & test_id_set:
        raise TrainingCompatibilityError(
            "Refit partition overlaps held-out test indices; aborted to prevent test leakage."
        )
    if len(dev_ids) < 2:
        raise TrainingCompatibilityError("Insufficient development rows to refit selected model.")

    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)
    t_cfg = target_transform or TargetTransformConfig(method="none")

    y_dev_info = validate_and_extract_regression_target(
        df.iloc[dev_ids][experiment_config.target_column],
        target_column=experiment_config.target_column,
        require_non_constant=True,
    )
    X_dev = df.iloc[dev_ids][selected_features]

    (
        _metrics,
        fitted_pipe,
        eff_params,
        adjustments,
        warnings,
        _fit_sec,
        _val_sec,
        _y_pred,
    ) = fit_and_evaluate_regression_partition(
        X_dev,
        y_dev_info.values,
        None,
        None,
        candidate=candidate,
        experiment_config=experiment_config,
        selected_features=selected_features,
        preprocessing_config=eff_prep,
        target_transform=t_cfg,
        max_cpu_workers=max_cpu_workers,
        preserve_pipeline=True,
        registry=registry,
    )
    if fitted_pipe is None:
        raise TrainingCompatibilityError("Regression refit did not produce a fitted pipeline.")

    return RegressionRefitResult(
        model_id=candidate.model_id,
        display_name=candidate.display_name,
        label=candidate.label,
        fitted_pipeline=fitted_pipe,
        refit_partitions_used=partitions_used,
        refit_row_count=len(dev_ids),
        held_out_test_row_count=len(test_ids),
        effective_hyperparameters=eff_params,
        applied_adjustments=adjustments,
        warnings=list(y_dev_info.warnings) + warnings,
        fit_duration_seconds=round(time.perf_counter() - t0, 4),
        input_features=list(fitted_pipe.input_features_),
        output_features=list(fitted_pipe.output_features_),
        target_metadata=y_dev_info.to_metadata_dict(),
        target_transform_method=t_cfg.method,
    )


def refit_selected_candidate(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    candidate: ResolvedCandidateConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    target_transform: TargetTransformConfig | None = None,
    include_validation_in_refit: bool = False,
    max_cpu_workers: int | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> RefitResult | RegressionRefitResult:
    """Task-aware final development refit dispatcher (strictly excluding held-out test)."""
    if is_regression_problem(experiment_config.problem_type.value):
        return refit_selected_regression_candidate(
            df,
            experiment_config=experiment_config,
            split_manifest=split_manifest,
            candidate=candidate,
            preprocessing_config=preprocessing_config,
            target_transform=target_transform,
            include_validation_in_refit=include_validation_in_refit,
            max_cpu_workers=max_cpu_workers,
            registry=registry,
        )
    return refit_selected_classification_candidate(
        df,
        experiment_config=experiment_config,
        split_manifest=split_manifest,
        candidate=candidate,
        preprocessing_config=preprocessing_config,
        include_validation_in_refit=include_validation_in_refit,
        max_cpu_workers=max_cpu_workers,
        registry=registry,
    )
