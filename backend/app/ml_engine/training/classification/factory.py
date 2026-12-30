"""Backward-compatible classification façade delegating to the unified shared model factory."""

from typing import Any

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.configuration import ResolvedCandidateConfig
from app.ml_engine.training.factory import MAX_ESTIMATOR_JOBS, BuiltEstimator, create_estimator
from app.ml_engine.training.registry import ModelRegistry

__all__ = ["BuiltEstimator", "MAX_ESTIMATOR_JOBS", "create_classification_estimator"]


def create_classification_estimator(
    candidate: ResolvedCandidateConfig,
    *,
    imbalance_strategy: str = "none",
    max_cpu_workers: int = 1,
    inside_parallel_cv: bool = False,
    deterministic_mode: bool = True,
    early_stopping_overrides: dict[str, Any] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> BuiltEstimator:
    """Instantiate an allowlisted classification estimator via the shared model factory."""
    return create_estimator(
        candidate,
        problem_type="binary_classification",
        imbalance_strategy=imbalance_strategy,
        max_cpu_workers=max_cpu_workers,
        inside_parallel_cv=inside_parallel_cv,
        deterministic_mode=deterministic_mode,
        early_stopping_overrides=early_stopping_overrides,
        registry=registry,
    )
