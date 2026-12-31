"""Comprehensive regression evaluation metrics wrapping M7 verified metric engine (Step 12)."""

from typing import Any

import numpy as np

from app.ml_engine.evaluation.exceptions import EvaluationExecutionError
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.training.exceptions import TrainingExecutionError
from app.ml_engine.training.regression.metrics import (
    REGRESSION_METRIC_CONVENTIONS,
    compute_regression_metrics,
)

REGRESSION_INTERPRETATION_NOTE = (
    "Regression metrics are evaluated strictly in original target units. Lower MAE, MSE, RMSE, "
    "and Median AE indicate smaller prediction errors under comparable conditions. R-squared "
    "(R²) measures variance explained relative to predicting the mean—it is not prediction "
    "accuracy and can be negative when predictions perform worse than a constant mean model."
)

PERCENTAGE_METRIC_LIMITATION_NOTE = (
    "Percentage-based metrics (MAPE and SMAPE) become unstable or undefined when actual targets "
    "are zero or close to zero, and treat positive and negative errors asymmetrically in MAPE."
)

_REGRESSION_UNIT_NOTES: dict[str, str] = {
    "mae": "Original target units",
    "mse": "Squared original target units",
    "rmse": "Original target units",
    "median_ae": "Original target units",
    "r2": "Dimensionless (1.0 optimal; negative worse than mean)",
    "explained_variance": "Dimensionless (1.0 optimal)",
    "mape": "Percentage (%) — undefined when any |y| < 1e-8",
    "smape": "Symmetric percentage (%) in [0, 200]%",
    "msle": "Squared log(1 + y) units — requires y >= 0 and y_pred >= 0",
    "rmsle": "Log(1 + y) units — requires y >= 0 and y_pred >= 0",
}

_REGRESSION_METRIC_ORDER = (
    "rmse",
    "mae",
    "mse",
    "r2",
    "median_ae",
    "explained_variance",
    "mape",
    "smape",
    "msle",
    "rmsle",
)


def compute_comprehensive_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    evaluation_source: str,
    target_column: str | None = None,
    target_units: str | None = None,
) -> dict[str, Any]:
    """Compute all 10 regression metrics in original units with explicit metadata & limitations."""
    try:
        base = compute_regression_metrics(y_true, y_pred)
    except TrainingExecutionError as exc:
        raise EvaluationExecutionError(str(exc)) from exc

    values: dict[str, float | None] = dict(base.get("values") or {})
    unavailable: dict[str, str] = dict(base.get("unavailable") or {})
    warnings: list[str] = list(base.get("warnings") or [])

    metrics_detailed: dict[str, dict[str, Any]] = {}
    for mid in _REGRESSION_METRIC_ORDER:
        spec = METRICS_REGISTRY.get(mid)
        defn = REGRESSION_METRIC_CONVENTIONS.get(mid) or (
            spec.description if spec is not None else f"Regression metric '{mid}'."
        )
        direction = spec.direction if spec is not None else "minimize"
        val = values.get(mid)
        unit_desc = _REGRESSION_UNIT_NOTES.get(mid, "Original target units")
        if target_units and "Original target units" in unit_desc:
            unit_desc = unit_desc.replace("Original target units", target_units)
        metrics_detailed[mid] = {
            "metric_id": mid,
            "value": val,
            "definition": defn,
            "evaluation_source": evaluation_source,
            "unit": unit_desc,
            "direction": direction,
            "available": val is not None,
            "unavailable_reason": unavailable.get(mid),
        }

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    return {
        "evaluation_source": evaluation_source,
        "target_column": target_column,
        "target_units": target_units or "original target units",
        "n_observations": int(len(yt)),
        "target_summary": {
            "min": round(float(np.min(yt)), 6),
            "max": round(float(np.max(yt)), 6),
            "mean": round(float(np.mean(yt)), 6),
            "median": round(float(np.median(yt)), 6),
            "std": round(float(np.std(yt, ddof=1)) if len(yt) >= 2 else 0.0, 6),
        },
        "metrics": metrics_detailed,
        "interpretation_note": REGRESSION_INTERPRETATION_NOTE,
        "percentage_metric_note": PERCENTAGE_METRIC_LIMITATION_NOTE,
        "warnings": warnings,
    }
