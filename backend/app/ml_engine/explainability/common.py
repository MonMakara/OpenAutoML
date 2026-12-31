"""Shared constants, enums, and JSON-safe helpers for Explainable AI (XAI)."""

from enum import StrEnum
import math
from typing import Any

XAI_SCHEMA_VERSION = "1.0"

DEFAULT_BACKGROUND_SAMPLE_SIZE = 100
MAX_BACKGROUND_SAMPLE_SIZE = 500
DEFAULT_EXPLANATION_SAMPLE_SIZE = 200
MAX_EXPLANATION_SAMPLE_SIZE = 500
DEFAULT_PERMUTATION_REPEATS = 5
MAX_PERMUTATION_REPEATS = 20
DEFAULT_PDP_GRID_RESOLUTION = 20
MAX_PDP_GRID_RESOLUTION = 50
DEFAULT_ICE_CURVES = 30
MAX_ICE_CURVES = 100
DEFAULT_LIME_NUM_SAMPLES = 500
MAX_LIME_NUM_SAMPLES = 2000

NON_CAUSAL_DISCLAIMER = (
    "Model explanations describe how the fitted pipeline uses input features to produce "
    "predictions. They do not establish causality, fairness, real-world safety, or "
    "generalization accuracy."
)


class ExplanationMethodId(StrEnum):
    NATIVE_IMPORTANCE = "native_importance"
    LINEAR_COEFFICIENTS = "linear_coefficients"
    PERMUTATION_IMPORTANCE = "permutation_importance"
    SHAP = "shap"
    LIME = "lime"
    PARTIAL_DEPENDENCE = "partial_dependence"
    ICE = "ice"


class ExplanationScope(StrEnum):
    GLOBAL = "global"
    LOCAL = "local"
    BOTH = "both"


class ExplanationOutputSpace(StrEnum):
    PROBABILITY = "probability"
    LOG_ODDS = "log_odds"
    DECISION_FUNCTION = "decision_function"
    RAW_PREDICTION = "raw_prediction"
    TRANSFORMED_TARGET = "transformed_target"


def sanitize_float(value: Any) -> float | None:
    """Convert numeric values to finite floats, returning None for NaN/Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval
