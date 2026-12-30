"""Development-only pipeline refit for selected hyperparameter optimization trials."""

from typing import Any

import pandas as pd

from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.comparison import (
    RefitResult,
    RegressionRefitResult,
    refit_selected_candidate,
)
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.ml_engine.training.registry import ModelRegistry


def refit_optimized_trial(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    model_id: str,
    hyperparameters: dict[str, Any],
    random_state: int | None = None,
    label: str | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    target_transform: TargetTransformConfig | None = None,
    include_validation_in_refit: bool = False,
    max_cpu_workers: int | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> RefitResult | RegressionRefitResult:
    """Refit a selected optimization trial strictly on permitted development data (never test)."""
    eff_rs = random_state if random_state is not None else experiment_config.random_state
    resolved = validate_candidate_config(
        CandidateModelConfig(
            model_id=model_id,
            label=label,
            hyperparameters=dict(hyperparameters),
            random_state=eff_rs,
        ),
        problem_type=experiment_config.problem_type.value,
        default_random_state=eff_rs,
        primary_metric=experiment_config.metrics.primary_metric,
        registry=registry,
    )
    return refit_selected_candidate(
        df,
        experiment_config=experiment_config,
        split_manifest=split_manifest,
        candidate=resolved,
        preprocessing_config=preprocessing_config,
        target_transform=target_transform,
        include_validation_in_refit=include_validation_in_refit,
        max_cpu_workers=max_cpu_workers,
        registry=registry,
    )
