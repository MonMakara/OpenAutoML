"""Basic validation residual diagnostics for regression candidates (read-only, JSON-safe)."""

from collections import defaultdict
from typing import Any

import numpy as np

from app.ml_engine.training.common import EvaluationSource

DEFAULT_MAX_DIAGNOSTIC_POINTS = 500
DEFAULT_RESIDUAL_HISTOGRAM_BINS = 20

DIAGNOSTIC_DISCLAIMER = (
    "Basic validation residual diagnostics computed strictly from cross-validation out-of-fold "
    "or validation-partition predictions. Held-out test data is never used. These plots aid "
    "model checking and do not imply causal relationships; comprehensive final diagnostics "
    "belong to Milestone 9."
)


def _round_finite(value: float, digits: int = 6) -> float:
    val = float(value)
    if not np.isfinite(val):
        return 0.0
    return round(val, digits)


def _build_residual_histogram(
    residuals: np.ndarray, *, max_bins: int = DEFAULT_RESIDUAL_HISTOGRAM_BINS
) -> list[dict[str, Any]]:
    """Build deterministic JSON-safe histogram bins for residuals."""
    n = int(len(residuals))
    if n == 0:
        return []
    r_min = float(np.min(residuals))
    r_max = float(np.max(residuals))
    if r_max - r_min <= 1e-12:
        center = _round_finite(r_min, 4)
        return [
            {
                "label": f"{center:g}",
                "bin_start": center,
                "bin_end": center,
                "count": n,
            }
        ]

    n_bins = max(4, min(int(max_bins), int(np.ceil(np.sqrt(n)))))
    counts, edges = np.histogram(residuals, bins=n_bins)
    bins: list[dict[str, Any]] = []
    for i, cnt in enumerate(counts):
        lo = _round_finite(float(edges[i]), 4)
        hi = _round_finite(float(edges[i + 1]), 4)
        bins.append(
            {
                "label": f"{lo:g} to {hi:g}",
                "bin_start": lo,
                "bin_end": hi,
                "count": int(cnt),
            }
        )
    return bins


def compute_regression_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    evaluation_source: str,
    is_repeated_cv: bool = False,
    repeat_handling_note: str | None = None,
    max_scatter_points: int = DEFAULT_MAX_DIAGNOSTIC_POINTS,
    histogram_bins: int = DEFAULT_RESIDUAL_HISTOGRAM_BINS,
) -> dict[str, Any]:
    """Compute bounded, JSON-safe basic residual diagnostics from validation predictions."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape or len(yt) == 0:
        return {
            "available": False,
            "reason": "No valid validation predictions available for diagnostics.",
            "evaluation_source": evaluation_source,
            "disclaimer": DIAGNOSTIC_DISCLAIMER,
        }

    finite_mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[finite_mask]
    yp = yp[finite_mask]
    n = int(len(yt))
    if n == 0:
        return {
            "available": False,
            "reason": "Validation predictions contained no finite values.",
            "evaluation_source": evaluation_source,
            "disclaimer": DIAGNOSTIC_DISCLAIMER,
        }

    residuals = yt - yp
    std_val = float(np.std(residuals, ddof=1)) if n >= 2 else 0.0
    q1, med, q3 = np.percentile(residuals, [25.0, 50.0, 75.0])

    residual_summary = {
        "count": n,
        "mean": _round_finite(float(np.mean(residuals))),
        "std": _round_finite(std_val),
        "min": _round_finite(float(np.min(residuals))),
        "q1": _round_finite(float(q1)),
        "median": _round_finite(float(med)),
        "q3": _round_finite(float(q3)),
        "max": _round_finite(float(np.max(residuals))),
        "abs_max": _round_finite(float(np.max(np.abs(residuals)))),
    }

    cap = max(20, int(max_scatter_points))
    sampled = n > cap
    if sampled:
        sample_idx = np.linspace(0, n - 1, cap, dtype=int)
    else:
        sample_idx = np.arange(n, dtype=int)

    actual_vs_predicted = [
        {
            "actual": _round_finite(float(yt[i])),
            "predicted": _round_finite(float(yp[i])),
        }
        for i in sample_idx
    ]
    residual_vs_predicted = [
        {
            "predicted": _round_finite(float(yp[i])),
            "residual": _round_finite(float(residuals[i])),
        }
        for i in sample_idx
    ]

    lo_val = float(min(np.min(yt[sample_idx]), np.min(yp[sample_idx])))
    hi_val = float(max(np.max(yt[sample_idx]), np.max(yp[sample_idx])))

    return {
        "available": True,
        "evaluation_source": evaluation_source,
        "residual_definition": "actual - predicted",
        "original_observation_count": n,
        "displayed_observation_count": int(len(sample_idx)),
        "sampled": sampled,
        "is_repeated_cv": bool(is_repeated_cv),
        "repeat_handling_note": repeat_handling_note,
        "residual_summary": residual_summary,
        "actual_vs_predicted": actual_vs_predicted,
        "ideal_line": {
            "min": _round_finite(lo_val),
            "max": _round_finite(hi_val),
        },
        "residual_vs_predicted": residual_vs_predicted,
        "zero_reference": 0.0,
        "residual_histogram": _build_residual_histogram(residuals, max_bins=histogram_bins),
        "disclaimer": DIAGNOSTIC_DISCLAIMER,
    }


def compute_cv_oof_diagnostics(
    oof_folds: list[dict[str, Any]],
    *,
    cv_strategy: str,
    max_scatter_points: int = DEFAULT_MAX_DIAGNOSTIC_POINTS,
    histogram_bins: int = DEFAULT_RESIDUAL_HISTOGRAM_BINS,
) -> dict[str, Any] | None:
    """Build diagnostics from CV out-of-fold predictions without double-counting repeated rows."""
    if not oof_folds:
        return None

    preds_by_row: dict[int, list[float]] = defaultdict(list)
    true_by_row: dict[int, float] = {}
    has_duplicate_rows = False

    for fold in oof_folds:
        row_ids = fold.get("val_row_ids") or []
        yt = np.asarray(fold.get("y_true"), dtype=np.float64).ravel()
        yp = np.asarray(fold.get("y_pred"), dtype=np.float64).ravel()
        for rid, t_val, p_val in zip(row_ids, yt, yp, strict=False):
            r_int = int(rid)
            if r_int in preds_by_row:
                has_duplicate_rows = True
            preds_by_row[r_int].append(float(p_val))
            true_by_row[r_int] = float(t_val)

    if not preds_by_row:
        return None

    ordered_ids = sorted(preds_by_row.keys())
    y_true_arr = np.asarray([true_by_row[r] for r in ordered_ids], dtype=np.float64)
    y_pred_arr = np.asarray(
        [float(np.mean(preds_by_row[r])) for r in ordered_ids], dtype=np.float64
    )

    is_repeated = cv_strategy == "repeated_kfold" or has_duplicate_rows
    repeat_note = (
        "Repeated cross-validation generated multiple out-of-fold predictions per observation; "
        "each unique observation's predictions were averaged across repeats so repeated rows "
        "are never treated as independent observations."
        if is_repeated
        else None
    )

    return compute_regression_diagnostics(
        y_true_arr,
        y_pred_arr,
        evaluation_source=EvaluationSource.CROSS_VALIDATION.value,
        is_repeated_cv=is_repeated,
        repeat_handling_note=repeat_note,
        max_scatter_points=max_scatter_points,
        histogram_bins=histogram_bins,
    )
