"""Advanced regression diagnostics: Q-Q, order, target ranges, feature groups & top errors."""

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.ml_engine.evaluation.classification_errors import _sanitize_feature_value
from app.ml_engine.evaluation.common import DIAGNOSTIC_NON_CAUSAL_NOTE, MAX_DIAGNOSTIC_SAMPLES

QQ_NON_OLS_CAVEAT = (
    "Residual normality is a classical OLS inference assumption and is NOT a universal requirement "
    "for accurate machine learning regressors (such as trees, forests, or boosting). Use this Q-Q "
    "plot to inspect skewness and heavy error tails, not as a pass/fail gate."
)


def _rf(v: float, digits: int = 6) -> float:
    fv = float(v)
    return round(fv, digits) if math.isfinite(fv) else 0.0


def compute_advanced_regression_diagnostics(
    row_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    evaluation_source: str,
    feature_df: pd.DataFrame | None = None,
    time_column: str | None = None,
    group_feature: str | None = None,
    split_strategy: str = "random",
    max_points: int = MAX_DIAGNOSTIC_SAMPLES,
    top_errors_limit: int = 25,
) -> dict[str, Any]:
    """Compute Q-Q, order, target-range, feature-group, and largest-error regression diagnostics."""
    rids = np.asarray(row_indices, dtype=int).ravel()
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    n = int(len(yt))

    if n == 0 or len(rids) != n or len(yp) != n:
        return {
            "available": False,
            "reason": "No aligned regression predictions available.",
            "evaluation_source": evaluation_source,
            "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
        }

    residuals = yt - yp
    abs_err = np.abs(residuals)
    cap = max(20, min(int(max_points), MAX_DIAGNOSTIC_SAMPLES))

    # 1. Normal Q-Q plot (requires >= 5 observations & non-zero residual std)
    r_std = float(np.std(residuals, ddof=1)) if n >= 2 else 0.0
    if n >= 5 and r_std > 1e-12:
        std_res = (residuals - float(np.mean(residuals))) / r_std
        (osm, osr), (slope, intercept, _r_val) = stats.probplot(std_res, dist="norm")
        qq_cap = min(cap, 300)
        qq_idx = (
            np.linspace(0, len(osm) - 1, qq_cap, dtype=int)
            if len(osm) > qq_cap
            else np.arange(len(osm), dtype=int)
        )
        qq_plot: dict[str, Any] = {
            "available": True,
            "total_points": int(len(osm)),
            "displayed_points": int(len(qq_idx)),
            "sampled": len(osm) > qq_cap,
            "slope": _rf(float(slope)),
            "intercept": _rf(float(intercept)),
            "points": [
                {"theoretical_quantile": _rf(float(osm[i])), "sample_quantile": _rf(float(osr[i]))}
                for i in qq_idx.tolist()
            ],
            "caveat": QQ_NON_OLS_CAVEAT,
        }
    else:
        qq_plot = {
            "available": False,
            "reason": "Q-Q plot requires at least 5 observations with non-zero residual variance.",
            "caveat": QQ_NON_OLS_CAVEAT,
        }

    # 2. Residuals by observation or chronological order
    order_mode = "observation_index"
    order_idx = np.arange(n, dtype=int)
    time_labels: list[str | None] = [None] * n
    if (
        time_column
        and feature_df is not None
        and time_column in feature_df.columns
        and len(feature_df) == n
    ):
        t_series = feature_df[time_column]
        try:
            order_idx = np.argsort(t_series.to_numpy(), kind="mergesort")
            order_mode = f"chronological ({time_column})"
            time_labels = [str(v) for v in t_series.iloc[order_idx].tolist()]
        except TypeError:
            order_idx = np.arange(n, dtype=int)

    seq_sample = np.linspace(0, n - 1, cap, dtype=int) if n > cap else np.arange(n, dtype=int)
    residuals_by_order = {
        "order_mode": order_mode,
        "total_observations": n,
        "displayed_observations": int(len(seq_sample)),
        "sampled": n > cap,
        "points": [
            {
                "position": int(pos),
                "row_index": int(rids[order_idx[pos]]),
                "time_label": time_labels[pos],
                "residual": _rf(float(residuals[order_idx[pos]])),
            }
            for pos in seq_sample.tolist()
        ],
    }

    # 3. Error distribution by actual target range (up to 5 quantile bins)
    target_ranges: list[dict[str, Any]] = []
    if n >= 5 and float(np.ptp(yt)) > 1e-12:
        n_q = min(5, max(2, n // 5))
        edges = np.unique(np.percentile(yt, np.linspace(0.0, 100.0, n_q + 1)))
        if len(edges) >= 2:
            for bi in range(len(edges) - 1):
                lo, hi = float(edges[bi]), float(edges[bi + 1])
                mask = (yt >= lo) & (yt <= hi if bi == len(edges) - 2 else yt < hi)
                cnt = int(np.sum(mask))
                if cnt == 0:
                    continue
                b_res = residuals[mask]
                target_ranges.append(
                    {
                        "range_label": f"[{lo:.3g}, {hi:.3g}]",
                        "count": cnt,
                        "mae": _rf(float(np.mean(np.abs(b_res)))),
                        "rmse": _rf(float(np.sqrt(np.mean(b_res**2)))),
                        "mean_residual": _rf(float(np.mean(b_res))),
                    }
                )

    # 4. Error distribution by compatible feature group (categorical/low-cardinality)
    feature_group_errors: dict[str, Any] = {
        "available": False,
        "feature": None,
        "groups": [],
        "reason": "No compatible low-cardinality feature available for group error breakdown.",
    }
    if feature_df is not None and len(feature_df) == n and len(feature_df.columns) > 0:
        chosen_col: str | None = None
        if group_feature and group_feature in feature_df.columns:
            chosen_col = group_feature
        else:
            for col in feature_df.columns:
                nunique = int(feature_df[col].nunique(dropna=True))
                if 2 <= nunique <= 12:
                    chosen_col = str(col)
                    break
        if chosen_col is not None:
            col_vals = feature_df[chosen_col].astype("object").fillna("(missing)").astype(str)
            top_cats = col_vals.value_counts().head(12).index.tolist()
            groups_out: list[dict[str, Any]] = []
            for cat in top_cats:
                g_mask = (col_vals == cat).to_numpy()
                g_cnt = int(np.sum(g_mask))
                if g_cnt == 0:
                    continue
                g_res = residuals[g_mask]
                groups_out.append(
                    {
                        "group": _sanitize_feature_value(chosen_col, cat),
                        "count": g_cnt,
                        "mae": _rf(float(np.mean(np.abs(g_res)))),
                        "rmse": _rf(float(np.sqrt(np.mean(g_res**2)))),
                        "mean_residual": _rf(float(np.mean(g_res))),
                    }
                )
            feature_group_errors = {
                "available": True,
                "feature": chosen_col,
                "groups": groups_out,
                "reason": None,
            }

    # 5. Top-K largest absolute prediction errors (bounded)
    err_cap = max(1, min(int(top_errors_limit), 50))
    err_order = np.argsort(-abs_err, kind="mergesort")[:err_cap]
    preview_cols = list(feature_df.columns[:6]) if feature_df is not None else []
    largest_errors: list[dict[str, Any]] = []
    for pos in err_order.tolist():
        snippet: dict[str, Any] = {}
        if feature_df is not None and pos < len(feature_df):
            row_obj = feature_df.iloc[pos]
            for c in preview_cols:
                snippet[str(c)] = _sanitize_feature_value(str(c), row_obj[c])
        largest_errors.append(
            {
                "row_index": int(rids[pos]),
                "actual": _rf(float(yt[pos])),
                "predicted": _rf(float(yp[pos])),
                "residual": _rf(float(residuals[pos])),
                "absolute_error": _rf(float(abs_err[pos])),
                "features": snippet,
            }
        )

    # 6. Documented diagnostic limitations
    limitations: list[str] = [DIAGNOSTIC_NON_CAUSAL_NOTE]
    if n < 30:
        limitations.append(
            f"Small evaluation sample (n={n}): quantile ranges, Q-Q plots, and group summaries "
            "have high sampling variability."
        )
    if split_strategy == "group":
        limitations.append("Grouped dataset split: errors within the same group may be correlated.")
    if split_strategy == "chronological":
        limitations.append(
            "Chronological split: residuals over time may exhibit autocorrelation or regime drift."
        )
    if len(target_ranges) >= 2:
        rmses = [r["rmse"] for r in target_ranges]
        if min(rmses) > 0 and max(rmses) / min(rmses) >= 2.0:
            limitations.append(
                "Observed error magnitude varies substantially across target ranges "
                "(potential heteroscedasticity; inspect target-range breakdown)."
            )

    return {
        "available": True,
        "evaluation_source": evaluation_source,
        "n_observations": n,
        "qq_plot": qq_plot,
        "residuals_by_order": residuals_by_order,
        "error_by_target_range": target_ranges,
        "error_by_feature_group": feature_group_errors,
        "largest_errors": largest_errors,
        "limitations": limitations,
        "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
    }
