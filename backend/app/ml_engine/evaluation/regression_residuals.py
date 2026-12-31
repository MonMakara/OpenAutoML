"""Comprehensive regression residual diagnostics (Step 13 / AML-090)."""

from typing import Any

import numpy as np

from app.ml_engine.evaluation.common import DIAGNOSTIC_NON_CAUSAL_NOTE, MAX_DIAGNOSTIC_SAMPLES
from app.ml_engine.training.regression.diagnostics import _build_residual_histogram


def _rf(val: float, digits: int = 6) -> float:
    fv = float(val)
    return round(fv, digits) if np.isfinite(fv) else 0.0


def compute_comprehensive_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    evaluation_source: str,
    max_scatter_points: int = MAX_DIAGNOSTIC_SAMPLES,
    histogram_bins: int = 20,
) -> dict[str, Any]:
    """Compute exact full-data residual summaries & bounded deterministic scatter/hist/box plots.

    Always defines Residual = Actual - Predicted. Summary statistics are computed on ALL
    evaluated observations (never approximated from sampled scatter points).
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(yt) == 0 or len(yt) != len(yp):
        return {
            "available": False,
            "reason": "No aligned regression predictions available for residual diagnostics.",
            "evaluation_source": evaluation_source,
            "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
        }

    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = int(len(yt))
    if n == 0:
        return {
            "available": False,
            "reason": "Predictions contain no finite numerical values.",
            "evaluation_source": evaluation_source,
            "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
        }

    residuals = yt - yp
    abs_err = np.abs(residuals)

    r_p05, r_q1, r_med, r_q3, r_p95 = np.percentile(residuals, [5.0, 25.0, 50.0, 75.0, 95.0])
    r_iqr = float(r_q3 - r_q1)
    r_std = float(np.std(residuals, ddof=1)) if n >= 2 else 0.0

    # Tukey box plot whiskers computed on full residual array
    lo_fence = float(r_q1 - 1.5 * r_iqr)
    hi_fence = float(r_q3 + 1.5 * r_iqr)
    in_fence = residuals[(residuals >= lo_fence) & (residuals <= hi_fence)]
    whisker_lo = float(np.min(in_fence)) if len(in_fence) > 0 else float(r_q1)
    whisker_hi = float(np.max(in_fence)) if len(in_fence) > 0 else float(r_q3)
    outlier_count = int(np.sum((residuals < lo_fence) | (residuals > hi_fence)))

    ae_q1, ae_med, ae_q3, ae_p95 = np.percentile(abs_err, [25.0, 50.0, 75.0, 95.0])
    ae_std = float(np.std(abs_err, ddof=1)) if n >= 2 else 0.0

    cap = max(20, min(int(max_scatter_points), MAX_DIAGNOSTIC_SAMPLES))
    sampled = n > cap
    if sampled:
        sample_idx = np.linspace(0, n - 1, cap, dtype=int)
        sampling_method = f"deterministic_uniform_index_stride (cap={cap})"
    else:
        sample_idx = np.arange(n, dtype=int)
        sampling_method = "none (all observations displayed)"

    actual_vs_pred = [{"actual": _rf(yt[i]), "predicted": _rf(yp[i])} for i in sample_idx.tolist()]
    residual_vs_pred = [
        {"predicted": _rf(yp[i]), "residual": _rf(residuals[i])} for i in sample_idx.tolist()
    ]

    val_min = _rf(min(float(np.min(yt)), float(np.min(yp))))
    val_max = _rf(max(float(np.max(yt)), float(np.max(yp))))

    return {
        "available": True,
        "formula": "Residual = Actual - Predicted",
        "evaluation_source": evaluation_source,
        "summary_computed_on": "full_evaluation_partition",
        "total_observations": n,
        "displayed_observations": int(len(sample_idx)),
        "sampled_for_display": sampled,
        "sampling_method": sampling_method,
        "residual_summary": {
            "count": n,
            "mean": _rf(float(np.mean(residuals))),
            "median": _rf(float(r_med)),
            "std": _rf(r_std),
            "min": _rf(float(np.min(residuals))),
            "p05": _rf(float(r_p05)),
            "q1": _rf(float(r_q1)),
            "q3": _rf(float(r_q3)),
            "p95": _rf(float(r_p95)),
            "iqr": _rf(r_iqr),
            "max": _rf(float(np.max(residuals))),
        },
        "absolute_error_summary": {
            "count": n,
            "mean": _rf(float(np.mean(abs_err))),
            "median": _rf(float(ae_med)),
            "std": _rf(ae_std),
            "min": _rf(float(np.min(abs_err))),
            "q1": _rf(float(ae_q1)),
            "q3": _rf(float(ae_q3)),
            "p95": _rf(float(ae_p95)),
            "max": _rf(float(np.max(abs_err))),
        },
        "residual_box_plot": {
            "min": _rf(float(np.min(residuals))),
            "whisker_low": _rf(whisker_lo),
            "q1": _rf(float(r_q1)),
            "median": _rf(float(r_med)),
            "q3": _rf(float(r_q3)),
            "whisker_high": _rf(whisker_hi),
            "max": _rf(float(np.max(residuals))),
            "outlier_count": outlier_count,
        },
        "reference_lines": {
            "actual_vs_predicted_ideal": [
                {"x": val_min, "y": val_min},
                {"x": val_max, "y": val_max},
            ],
            "zero_residual": 0.0,
        },
        "actual_vs_predicted": actual_vs_pred,
        "residual_vs_predicted": residual_vs_pred,
        "residual_histogram": _build_residual_histogram(residuals, max_bins=histogram_bins),
        "absolute_error_histogram": _build_residual_histogram(abs_err, max_bins=histogram_bins),
        "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
    }
