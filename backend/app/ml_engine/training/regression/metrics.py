"""Regression metric calculations with explicit unavailable-metric conventions (original units)."""

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from app.ml_engine.training.exceptions import TrainingExecutionError

MAPE_ZERO_TOLERANCE = 1e-8

REGRESSION_METRIC_CONVENTIONS: dict[str, str] = {
    "mape": (
        "Computed as 100 * mean(|y_true - y_pred| / |y_true|) when all |y_true| >= 1e-8; "
        "explicitly marked unavailable if any evaluation target is zero or near-zero."
    ),
    "smape": (
        "Computed as 100 * mean(2 * |y_true - y_pred| / (|y_true| + |y_pred|)) in [0, 200]%, "
        "defining 0% error when both actual and predicted values are exactly 0."
    ),
    "msle": (
        "Computed as mean((ln(1 + y_true) - ln(1 + y_pred))^2) strictly when all actual and "
        "predicted values are >= 0; predictions are never silently clipped."
    ),
    "rmsle": "Square root of MSLE under the exact same non-negativity constraint.",
    "r2": (
        "Coefficient of determination R² (1 - SS_res / SS_tot). Negative values are preserved "
        "visibly when predictions perform worse than predicting the mean."
    ),
}


def _clean_float(value: Any) -> float | None:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, 6)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Calculate all 10 regression metrics honestly in original target units.

    Raises `TrainingExecutionError` if predictions contain NaN or +/-Infinity rather
    than silently correcting them.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if len(yt) == 0 or len(yt) != len(yp):
        raise TrainingExecutionError(
            f"Evaluation arrays are empty or misaligned (y_true={len(yt)}, y_pred={len(yp)})."
        )
    if not np.all(np.isfinite(yt)):
        raise TrainingExecutionError("Evaluation ground-truth targets contain non-finite values.")
    if not np.all(np.isfinite(yp)):
        raise TrainingExecutionError(
            "Model produced non-finite (NaN or Infinity) predictions; metric calculation aborted."
        )

    values: dict[str, float | None] = {}
    unavailable: dict[str, str] = {}
    warnings: list[str] = []

    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = math.sqrt(max(0.0, mse))
    med_ae = float(median_absolute_error(yt, yp))

    values["mae"] = _clean_float(mae)
    values["mse"] = _clean_float(mse)
    values["rmse"] = _clean_float(rmse)
    values["median_ae"] = _clean_float(med_ae)

    # R² and Explained Variance require >= 2 observations and non-zero target variance.
    y_var = float(np.var(yt))
    if len(yt) < 2:
        reason = "Requires at least 2 evaluation observations."
        values["r2"] = None
        unavailable["r2"] = reason
        values["explained_variance"] = None
        unavailable["explained_variance"] = reason
    elif y_var == 0.0:
        reason = "Undefined because ground-truth evaluation target is constant (zero variance)."
        values["r2"] = None
        unavailable["r2"] = reason
        values["explained_variance"] = None
        unavailable["explained_variance"] = reason
        warnings.append(reason)
    else:
        r2_val = _clean_float(r2_score(yt, yp))
        values["r2"] = r2_val
        if r2_val is not None and r2_val < 0.0:
            warnings.append(
                f"Negative R² ({r2_val:.4f}) indicates predictions performed worse than a constant "
                "mean baseline on this evaluation partition."
            )
        values["explained_variance"] = _clean_float(explained_variance_score(yt, yp))

    # MAPE: strict zero / near-zero guard (never fabricate with silent epsilon).
    if bool(np.any(np.abs(yt) < MAPE_ZERO_TOLERANCE)):
        values["mape"] = None
        unavailable["mape"] = (
            "MAPE is undefined because evaluation targets contain zero or near-zero values "
            f"(|y| < {MAPE_ZERO_TOLERANCE})."
        )
    else:
        mape_pct = float(np.mean(np.abs((yt - yp) / yt)) * 100.0)
        values["mape"] = _clean_float(mape_pct)

    # SMAPE: 100 * mean(2 * |y - y_hat| / (|y| + |y_hat|)), 0 when both 0.
    denom = np.abs(yt) + np.abs(yp)
    abs_err = np.abs(yt - yp)
    smape_terms = np.divide(
        2.0 * abs_err, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom != 0.0
    )
    values["smape"] = _clean_float(float(np.mean(smape_terms) * 100.0))

    # MSLE & RMSLE: strictly require y_true >= 0 AND y_pred >= 0 (never silently clip!).
    if bool(np.any(yt < 0.0)):
        reason = "Logarithmic error metrics require non-negative ground-truth targets (y >= 0)."
        values["msle"] = None
        unavailable["msle"] = reason
        values["rmsle"] = None
        unavailable["rmsle"] = reason
    elif bool(np.any(yp < 0.0)):
        reason = (
            "Logarithmic error metrics are unavailable because the model produced negative "
            "predictions (predictions are never silently clipped)."
        )
        values["msle"] = None
        unavailable["msle"] = reason
        values["rmsle"] = None
        unavailable["rmsle"] = reason
    else:
        msle_val = float(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2))
        values["msle"] = _clean_float(msle_val)
        values["rmsle"] = _clean_float(math.sqrt(max(0.0, msle_val)))

    return {
        "values": values,
        "unavailable": unavailable,
        "warnings": warnings,
        "conventions": REGRESSION_METRIC_CONVENTIONS,
    }
