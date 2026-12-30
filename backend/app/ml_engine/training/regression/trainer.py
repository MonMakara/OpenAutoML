"""Single-candidate regression trainer enforcing strict leakage boundaries and original units."""

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.trainer import resolve_effective_features
from app.ml_engine.training.common import CandidateStatus, EvaluationSource
from app.ml_engine.training.configuration import ResolvedCandidateConfig, TargetTransformConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError, TrainingError
from app.ml_engine.training.factory import create_estimator
from app.ml_engine.training.registry import ModelRegistry
from app.ml_engine.training.regression.metrics import compute_regression_metrics
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.ml_engine.training.regression.target import validate_and_extract_regression_target
from app.ml_engine.training.regression.target_transforms import wrap_regressor_with_target_transform


@dataclass
class RegressionCandidateOutcome:
    """Structured outcome for training & evaluating one regression candidate."""

    model_id: str
    display_name: str
    label: str
    is_baseline: bool
    status: str
    evaluation_source: str | None
    primary_metric_name: str
    primary_metric_value: float | None
    metrics: dict[str, Any] | None = None
    target_metadata: dict[str, Any] | None = None
    target_transform_method: str = "none"
    effective_hyperparameters: dict[str, Any] = field(default_factory=dict)
    applied_adjustments: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    fit_duration_seconds: float = 0.0
    validation_duration_seconds: float = 0.0
    total_duration_seconds: float = 0.0
    validation_actual: np.ndarray | None = None
    validation_predicted: np.ndarray | None = None
    fitted_pipeline: RegressionTrainingPipeline | None = None


def fit_and_evaluate_regression_partition(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    *,
    candidate: ResolvedCandidateConfig,
    experiment_config: ExperimentConfig,
    selected_features: list[str],
    preprocessing_config: PreprocessingConfig | None = None,
    target_transform: TargetTransformConfig | None = None,
    max_cpu_workers: int | None = None,
    inside_parallel_cv: bool = False,
    preserve_pipeline: bool = False,
    early_stopping_overrides: dict[str, Any] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> tuple[
    dict[str, Any] | None,
    RegressionTrainingPipeline | None,
    dict[str, Any],
    list[str],
    list[str],
    float,
    float,
    np.ndarray | None,
]:
    """Fit one regressor on training data and evaluate on permitted validation data only."""
    if experiment_config.imbalance.strategy != "none":
        raise TrainingCompatibilityError(
            f"Class imbalance strategy '{experiment_config.imbalance.strategy}' cannot be used "
            "with regression experiments; set imbalance strategy to 'none'."
        )

    spec = registry.get(candidate.model_id)
    workers = (
        max_cpu_workers
        if max_cpu_workers is not None
        else experiment_config.resources.max_cpu_workers
    )
    built = create_estimator(
        candidate,
        problem_type=ProblemType.REGRESSION.value,
        max_cpu_workers=workers,
        inside_parallel_cv=inside_parallel_cv,
        deterministic_mode=experiment_config.resources.deterministic_mode,
        early_stopping_overrides=early_stopping_overrides,
        registry=registry,
    )
    t_cfg = target_transform or TargetTransformConfig(method="none")
    wrapped_est, t_notes = wrap_regressor_with_target_transform(
        built.estimator,
        t_cfg,
        y_train,
        is_baseline=candidate.is_baseline,
    )

    t_fit0 = time.perf_counter()
    pipe = RegressionTrainingPipeline(
        estimator=wrapped_est,
        model_spec=spec,
        selected_features=selected_features,
        target_column=experiment_config.target_column,
        preprocessing_config=None if candidate.is_baseline else preprocessing_config,
        imbalance_strategy="none",
    ).fit(X_train, y_train)
    fit_sec = round(time.perf_counter() - t_fit0, 4)

    adjustments = list(pipe.applied_adjustments_) + list(t_notes)
    warnings = list(built.warnings) + list(pipe.warnings_)
    metrics_payload: dict[str, Any] | None = None
    val_sec = 0.0
    y_pred_val: np.ndarray | None = None

    if X_val is not None and y_val is not None and len(X_val) > 0:
        t_val0 = time.perf_counter()
        y_pred_val = pipe.predict(X_val)
        metrics_payload = compute_regression_metrics(y_val, y_pred_val)
        val_sec = round(time.perf_counter() - t_val0, 4)
        warnings.extend(metrics_payload.get("warnings", []))

    return (
        metrics_payload,
        pipe if preserve_pipeline else None,
        built.effective_params,
        adjustments,
        warnings,
        fit_sec,
        val_sec,
        y_pred_val,
    )


def train_single_regression_candidate(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    candidate: ResolvedCandidateConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    target_transform: TargetTransformConfig | None = None,
    max_cpu_workers: int | None = None,
    preserve_fitted_pipeline: bool = False,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> RegressionCandidateOutcome:
    """Train and validate one regression candidate on permitted partitions only (never held-out test)."""
    t0 = time.perf_counter()
    primary_metric = experiment_config.metrics.primary_metric
    t_cfg = target_transform or TargetTransformConfig(method="none")

    if experiment_config.problem_type.value != ProblemType.REGRESSION.value:
        raise TrainingCompatibilityError(
            f"Regression trainer requires problem_type='regression', got '{experiment_config.problem_type.value}'."
        )

    train_idx = [int(i) for i in split_manifest.get("train_indices", [])]
    val_idx = [int(i) for i in split_manifest.get("validation_indices", [])]
    if len(train_idx) < 2:
        raise TrainingCompatibilityError("Split manifest contains fewer than 2 training rows.")

    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)

    y_train_info = validate_and_extract_regression_target(
        df.iloc[train_idx][experiment_config.target_column],
        target_column=experiment_config.target_column,
        require_non_constant=True,
    )
    X_train = df.iloc[train_idx][selected_features]

    X_val = df.iloc[val_idx][selected_features] if val_idx else None
    y_val_arr: np.ndarray | None = None
    if val_idx:
        y_val_info = validate_and_extract_regression_target(
            df.iloc[val_idx][experiment_config.target_column],
            target_column=experiment_config.target_column,
            require_non_constant=False,
            min_observations=1,
        )
        y_val_arr = y_val_info.values

    try:
        (
            metrics_payload,
            fitted_pipe,
            eff_params,
            adjustments,
            warnings,
            fit_sec,
            val_sec,
            y_pred_val,
        ) = fit_and_evaluate_regression_partition(
            X_train,
            y_train_info.values,
            X_val,
            y_val_arr,
            candidate=candidate,
            experiment_config=experiment_config,
            selected_features=selected_features,
            preprocessing_config=eff_prep,
            target_transform=t_cfg,
            max_cpu_workers=max_cpu_workers,
            preserve_pipeline=preserve_fitted_pipeline,
            registry=registry,
        )
    except TrainingError as exc:
        return RegressionCandidateOutcome(
            model_id=candidate.model_id,
            display_name=candidate.display_name,
            label=candidate.label,
            is_baseline=candidate.is_baseline,
            status=CandidateStatus.FAILED.value,
            evaluation_source=EvaluationSource.VALIDATION_PARTITION.value if val_idx else None,
            primary_metric_name=primary_metric,
            primary_metric_value=None,
            target_metadata=y_train_info.to_metadata_dict(),
            target_transform_method=t_cfg.method,
            warnings=list(candidate.warnings),
            error_code=exc.__class__.__name__,
            error_message=str(exc),
            total_duration_seconds=round(time.perf_counter() - t0, 4),
        )
    except Exception as exc:  # noqa: BLE001
        return RegressionCandidateOutcome(
            model_id=candidate.model_id,
            display_name=candidate.display_name,
            label=candidate.label,
            is_baseline=candidate.is_baseline,
            status=CandidateStatus.FAILED.value,
            evaluation_source=EvaluationSource.VALIDATION_PARTITION.value if val_idx else None,
            primary_metric_name=primary_metric,
            primary_metric_value=None,
            target_metadata=y_train_info.to_metadata_dict(),
            target_transform_method=t_cfg.method,
            warnings=list(candidate.warnings),
            error_code="UnexpectedRegressorError",
            error_message=f"Regressor '{candidate.display_name}' failed during training: {exc}",
            total_duration_seconds=round(time.perf_counter() - t0, 4),
        )

    primary_val = (
        metrics_payload["values"].get(primary_metric) if metrics_payload is not None else None
    )
    return RegressionCandidateOutcome(
        model_id=candidate.model_id,
        display_name=candidate.display_name,
        label=candidate.label,
        is_baseline=candidate.is_baseline,
        status=CandidateStatus.COMPLETED.value,
        evaluation_source=(
            EvaluationSource.VALIDATION_PARTITION.value
            if val_idx
            else EvaluationSource.DEVELOPMENT_REFIT.value
        ),
        primary_metric_name=primary_metric,
        primary_metric_value=primary_val,
        metrics=metrics_payload,
        target_metadata=y_train_info.to_metadata_dict(),
        target_transform_method=t_cfg.method,
        effective_hyperparameters=eff_params,
        applied_adjustments=adjustments,
        warnings=list(y_train_info.warnings) + warnings,
        fit_duration_seconds=fit_sec,
        validation_duration_seconds=val_sec,
        total_duration_seconds=round(time.perf_counter() - t0, 4),
        validation_actual=y_val_arr,
        validation_predicted=y_pred_val,
        fitted_pipeline=fitted_pipe,
    )
