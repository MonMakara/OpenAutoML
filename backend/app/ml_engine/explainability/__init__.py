"""Pure, framework-agnostic Explainable AI (XAI) package for OpenAutoML."""

from app.ml_engine.explainability.common import (
    DEFAULT_BACKGROUND_SAMPLE_SIZE,
    DEFAULT_EXPLANATION_SAMPLE_SIZE,
    DEFAULT_ICE_CURVES,
    DEFAULT_PDP_GRID_RESOLUTION,
    DEFAULT_PERMUTATION_REPEATS,
    MAX_BACKGROUND_SAMPLE_SIZE,
    MAX_EXPLANATION_SAMPLE_SIZE,
    MAX_ICE_CURVES,
    MAX_PDP_GRID_RESOLUTION,
    MAX_PERMUTATION_REPEATS,
    XAI_SCHEMA_VERSION,
    ExplanationMethodId,
    ExplanationOutputSpace,
    ExplanationScope,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityConfigError,
    ExplainabilityDataError,
    ExplainabilityDependencyError,
    ExplainabilityError,
    ExplainabilityExecutionError,
)

__all__ = [
    "DEFAULT_BACKGROUND_SAMPLE_SIZE",
    "DEFAULT_EXPLANATION_SAMPLE_SIZE",
    "DEFAULT_ICE_CURVES",
    "DEFAULT_PDP_GRID_RESOLUTION",
    "DEFAULT_PERMUTATION_REPEATS",
    "ExplanationMethodId",
    "ExplanationOutputSpace",
    "ExplanationScope",
    "ExplainabilityCompatibilityError",
    "ExplainabilityConfigError",
    "ExplainabilityDataError",
    "ExplainabilityDependencyError",
    "ExplainabilityError",
    "ExplainabilityExecutionError",
    "MAX_BACKGROUND_SAMPLE_SIZE",
    "MAX_EXPLANATION_SAMPLE_SIZE",
    "MAX_ICE_CURVES",
    "MAX_PDP_GRID_RESOLUTION",
    "MAX_PERMUTATION_REPEATS",
    "XAI_SCHEMA_VERSION",
]
