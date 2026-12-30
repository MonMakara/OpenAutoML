"""Single-candidate classification trainer enforcing strict leakage boundaries."""

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.experiments.feature_validation import validate_feature_selection
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.factory import create_classification_estimator
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.metrics import compute_classification_metrics
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.common import CandidateStatus, EvaluationSource
from app.ml_engine.training.configuration import ResolvedCandidateConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError, TrainingError
from app.ml_engine.training.imbalance import build_training_resampler
from app.ml_engine.training.registry import ModelRegistry


@dataclass
class CandidateTrainingOutcome:
    """Structured outcome for training & evaluating one classification candidate."""

    model_id: str
    display_name: str
    label: str
    is_baseline: bool
    status: str
    evaluation_source: str | None
    primary_metric_name: str
    primary_metric_value: float | None
    metrics: dict[str, Any] | None = None
    effective_hyperparameters: dict[str, Any] = field(default_factory=dict)
    applied_adjustments: list[str] = field(default_factory=list)
    resampling_summary: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    fit_duration_seconds: float = 0.0
    validation_duration_seconds: float = 0.0
    total_duration_seconds: float = 0.0
    label_mapping: dict[str, Any] | None = None
    fitted_pipeline: ClassificationTrainingPipeline | None = None
    label_manager: TargetLabelManager | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "label": self.label,
            "is_baseline": self.is_baseline,
            "status": self.status,
            "evaluation_source": self.evaluation_source,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric_value": self.primary_metric_value,
            "metrics": self.metrics,
            "effective_hyperparameters": self.effective_hyperparameters,
            "applied_adjustments": self.applied_adjustments,
            "resampling_summary": self.resampling_summary,
            "warnings": self.warnings,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "fit_duration_seconds": self.fit_duration_seconds,
            "validation_duration_seconds": self.validation_duration_seconds,
            "total_duration_seconds": self.total_duration_seconds,
            "label_mapping": self.label_mapping,
        }


def resolve_effective_features(
    df: pd.DataFrame,
    experiment_config: ExperimentConfig,
    preprocessing_config: PreprocessingConfig | None = None,
) -> list[str]:
    """Validate and return ordered input feature columns (target strictly excluded)."""
    feat_res = validate_feature_selection(
        df,
        target_column=experiment_config.target_column,
        selected_features=experiment_config.selected_features,
        excluded_features=experiment_config.excluded_features,
        group_column=experiment_config.split.group_column,
        time_column=experiment_config.split.time_column,
        include_split_columns_as_features=experiment_config.split.include_split_columns_as_features,
        preprocessing_config=preprocessing_config,
    )
    if not feat_res["valid"]:
        raise TrainingCompatibilityError(feat_res["errors"][0]["message"])
    return list(feat_res["effective_features"])


def has_categorical_input_features(df: pd.DataFrame, features: list[str]) -> bool:
    for col in features:
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            return True
    return False


def fit_and_evaluate_partition(
    X_train: pd.DataFrame,
    y_train_encoded: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val_encoded: np.ndarray | None,
    *,
    candidate: ResolvedCandidateConfig,
    experiment_config: ExperimentConfig,
    label_manager: TargetLabelManager,
    selected_features: list[str],
    preprocessing_config: PreprocessingConfig | None = None,
    has_categoricals: bool = False,
    max_cpu_workers: int | None = None,
    inside_parallel_cv: bool = False,
    preserve_pipeline: bool = False,
    early_stopping_overrides: dict[str, Any] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> tuple[
    dict[str, Any] | None,
    ClassificationTrainingPipeline | None,
    dict[str, Any],
    list[str],
    list[str],
    dict[str, Any] | None,
    float,
    float,
]:
    """Fit one candidate on training data and evaluate on permitted validation data only."""
    spec = registry.get(candidate.model_id)
    workers = (
        max_cpu_workers
        if max_cpu_workers is not None
        else experiment_config.resources.max_cpu_workers
    )
    built = create_classification_estimator(
        candidate,
        imbalance_strategy=experiment_config.imbalance.strategy,
        max_cpu_workers=workers,
        inside_parallel_cv=inside_parallel_cv,
        deterministic_mode=experiment_config.resources.deterministic_mode,
        early_stopping_overrides=early_stopping_overrides,
        registry=registry,
    )
    resampler = (
        None
        if candidate.is_baseline
        else build_training_resampler(
            experiment_config.imbalance,
            random_state=candidate.random_state,
            has_categorical_features=has_categoricals,
        )
    )

    t_fit0 = time.perf_counter()
    pipe = ClassificationTrainingPipeline(
        estimator=built.estimator,
        model_spec=spec,
        selected_features=selected_features,
        target_column=experiment_config.target_column,
        preprocessing_config=None if candidate.is_baseline else preprocessing_config,
    ).fit(X_train, y_train_encoded, resampler_fn=resampler)
    fit_sec = round(time.perf_counter() - t_fit0, 4)

    warnings = list(built.warnings) + list(pipe.warnings_)
    metrics_payload: dict[str, Any] | None = None
    val_sec = 0.0

    if X_val is not None and y_val_encoded is not None and len(X_val) > 0:
        t_val0 = time.perf_counter()
        y_pred = pipe.predict(X_val)
        raw_proba = pipe.predict_proba(X_val)
        aligned_proba = (
            label_manager.align_probabilities(raw_proba, built.estimator.classes_)
            if raw_proba is not None and hasattr(built.estimator, "classes_")
            else None
        )
        dec_scores = None if aligned_proba is not None else pipe.decision_function(X_val)
        metrics_payload = compute_classification_metrics(
            y_val_encoded,
            y_pred,
            label_manager=label_manager,
            y_proba=aligned_proba,
            decision_scores=dec_scores,
            averaging=experiment_config.metrics.averaging,
        )
        val_sec = round(time.perf_counter() - t_val0, 4)
        warnings.extend(metrics_payload.get("warnings", []))

    return (
        metrics_payload,
        pipe if preserve_pipeline else None,
        built.effective_params,
        list(pipe.applied_adjustments_),
        warnings,
        pipe.resampling_summary_,
        fit_sec,
        val_sec,
    )


def train_single_classification_candidate(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    candidate: ResolvedCandidateConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    max_cpu_workers: int | None = None,
    preserve_fitted_pipeline: bool = False,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> CandidateTrainingOutcome:
    """Train and validate a single classification candidate using ONLY permitted partitions.

    Held-out `test_indices` are NEVER read or evaluated by this function.
    """
    t0 = time.perf_counter()
    primary_metric = experiment_config.metrics.primary_metric

    if experiment_config.problem_type.value not in (
        ProblemType.BINARY_CLASSIFICATION.value,
        ProblemType.MULTICLASS_CLASSIFICATION.value,
    ):
        raise TrainingCompatibilityError(
            f"Classification trainer supports binary/multiclass classification only, "
            f"got '{experiment_config.problem_type.value}'."
        )

    train_idx: list[int] = [int(i) for i in split_manifest.get("train_indices", [])]
    val_idx: list[int] = [int(i) for i in split_manifest.get("validation_indices", [])]
    if len(train_idx) < 2:
        raise TrainingCompatibilityError("Split manifest contains fewer than 2 training rows.")

    eff_prep = preprocessing_config or experiment_config.preprocessing_config_snapshot
    selected_features = resolve_effective_features(df, experiment_config, eff_prep)
    has_cats = has_categorical_input_features(df, selected_features)

    # Fit label mapping strictly on training partition (never peeking at held-out test).
    label_mgr = TargetLabelManager(
        problem_type=experiment_config.problem_type.value,
        positive_label=experiment_config.metrics.positive_label,
    ).fit(df.iloc[train_idx][experiment_config.target_column])

    X_train = df.iloc[train_idx][selected_features]
    y_train_enc = label_mgr.transform(df.iloc[train_idx][experiment_config.target_column])

    X_val = df.iloc[val_idx][selected_features] if val_idx else None
    y_val_enc = (
        label_mgr.transform(df.iloc[val_idx][experiment_config.target_column]) if val_idx else None
    )

    try:
        (
            metrics_payload,
            fitted_pipe,
            eff_params,
            adjustments,
            warnings,
            resamp_summary,
            fit_sec,
            val_sec,
        ) = fit_and_evaluate_partition(
            X_train,
            y_train_enc,
            X_val,
            y_val_enc,
            candidate=candidate,
            experiment_config=experiment_config,
            label_manager=label_mgr,
            selected_features=selected_features,
            preprocessing_config=eff_prep,
            has_categoricals=has_cats,
            max_cpu_workers=max_cpu_workers,
            preserve_pipeline=preserve_fitted_pipeline,
            registry=registry,
        )
    except TrainingError as exc:
        return CandidateTrainingOutcome(
            model_id=candidate.model_id,
            display_name=candidate.display_name,
            label=candidate.label,
            is_baseline=candidate.is_baseline,
            status=CandidateStatus.FAILED.value,
            evaluation_source=EvaluationSource.VALIDATION_PARTITION.value if val_idx else None,
            primary_metric_name=primary_metric,
            primary_metric_value=None,
            warnings=list(candidate.warnings),
            error_code=exc.__class__.__name__,
            error_message=str(exc),
            total_duration_seconds=round(time.perf_counter() - t0, 4),
            label_mapping=label_mgr.to_dict(),
        )
    except Exception as exc:  # noqa: BLE001 — capture unexpected estimator crashes cleanly
        return CandidateTrainingOutcome(
            model_id=candidate.model_id,
            display_name=candidate.display_name,
            label=candidate.label,
            is_baseline=candidate.is_baseline,
            status=CandidateStatus.FAILED.value,
            evaluation_source=EvaluationSource.VALIDATION_PARTITION.value if val_idx else None,
            primary_metric_name=primary_metric,
            primary_metric_value=None,
            warnings=list(candidate.warnings),
            error_code="UnexpectedEstimatorError",
            error_message=f"Model '{candidate.display_name}' failed during training: {exc}",
            total_duration_seconds=round(time.perf_counter() - t0, 4),
            label_mapping=label_mgr.to_dict(),
        )

    primary_val = (
        metrics_payload["values"].get(primary_metric) if metrics_payload is not None else None
    )
    return CandidateTrainingOutcome(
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
        effective_hyperparameters=eff_params,
        applied_adjustments=adjustments,
        resampling_summary=resamp_summary,
        warnings=warnings,
        fit_duration_seconds=fit_sec,
        validation_duration_seconds=val_sec,
        total_duration_seconds=round(time.perf_counter() - t0, 4),
        label_mapping=label_mgr.to_dict(),
        fitted_pipeline=fitted_pipe,
        label_manager=label_mgr if preserve_fitted_pipeline else None,
    )
