"""Read-only statistical outlier detection (IQR and Z-score) for EDA."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    EDACompatibilityError,
    EDAParameterError,
    ensure_columns_exist,
    get_column_series,
    round_or_none,
)

SUPPORTED_OUTLIER_METHODS = ("iqr", "zscore", "both")
DEFAULT_IQR_MULTIPLIER = 1.5
MIN_IQR_MULTIPLIER = 0.5
MAX_IQR_MULTIPLIER = 10.0

DEFAULT_Z_THRESHOLD = 3.0
MIN_Z_THRESHOLD = 1.0
MAX_Z_THRESHOLD = 10.0

MAX_OUTLIER_COLUMNS = 40
MAX_OUTLIER_SAMPLES = 25


def _extract_indexed_finite_numeric(series: pd.Series) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return `(row_indices, finite_values, missing_count, non_finite_count)` without mutating."""
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    if non_null.empty:
        return np.array([], dtype=int), np.array([], dtype=float), missing_count, 0

    numeric = pd.to_numeric(non_null, errors="coerce")
    valid = numeric.dropna()
    arr = valid.to_numpy(dtype=float)
    finite_mask = np.isfinite(arr)
    non_finite_count = int(np.sum(~finite_mask))

    finite_values = arr[finite_mask]
    finite_indices = valid.index.to_numpy()[finite_mask]
    return finite_indices, finite_values, missing_count, non_finite_count


def _compute_iqr_for_column(
    indices: np.ndarray,
    values: np.ndarray,
    multiplier: float,
) -> dict[str, Any]:
    """Compute IQR-based outlier bounds and candidate counts."""
    n = int(values.size)
    if n < 4:
        return {
            "applicable": False,
            "reason": "At least 4 finite observations are recommended for IQR outlier bounds.",
            "q1": None,
            "q3": None,
            "iqr": None,
            "multiplier": multiplier,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outlier_percentage": 0.0,
            "sample_outliers": [],
        }

    q1, q3 = np.percentile(values, [25, 75])
    iqr = float(q3 - q1)
    lower = float(q1 - multiplier * iqr)
    upper = float(q3 + multiplier * iqr)

    if iqr == 0.0:
        # Constant or heavily tied distribution: only values strictly outside Q1==Q3 are flagged.
        mask = (values < lower) | (values > upper)
        note = (
            "IQR is 0 (constant or heavily concentrated distribution); "
            "any value different from Q1/Q3 falls outside the bounds."
        )
    else:
        mask = (values < lower) | (values > upper)
        note = None

    outlier_idx = indices[mask]
    outlier_vals = values[mask]
    outlier_count = int(outlier_vals.size)
    outlier_pct = round((outlier_count / n) * 100.0, 2) if n > 0 else 0.0

    # Sort sample by absolute distance from median for informative preview.
    median_val = float(np.median(values))
    order = np.argsort(-np.abs(outlier_vals - median_val))[:MAX_OUTLIER_SAMPLES]
    samples = [
        {
            "row_index": int(outlier_idx[pos]),
            "value": round_or_none(outlier_vals[pos]),
        }
        for pos in order
    ]

    return {
        "applicable": True,
        "reason": note,
        "q1": round_or_none(q1),
        "q3": round_or_none(q3),
        "iqr": round_or_none(iqr),
        "multiplier": multiplier,
        "lower_bound": round_or_none(lower),
        "upper_bound": round_or_none(upper),
        "outlier_count": outlier_count,
        "outlier_percentage": outlier_pct,
        "sample_outliers": samples,
    }


def _compute_zscore_for_column(
    indices: np.ndarray,
    values: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute sample Z-score (ddof=1) outlier counts and candidates."""
    n = int(values.size)
    if n < 2:
        return {
            "applicable": False,
            "reason": "At least 2 finite observations are required to compute sample Z-scores.",
            "mean": round_or_none(float(np.mean(values))) if n == 1 else None,
            "std": None,
            "z_threshold": threshold,
            "outlier_count": 0,
            "outlier_percentage": 0.0,
            "sample_outliers": [],
        }

    mean_val = float(np.mean(values))
    std_val = float(np.std(values, ddof=1))
    if std_val == 0.0 or not np.isfinite(std_val):
        return {
            "applicable": False,
            "reason": "Standard deviation is 0 (constant column); Z-scores are undefined.",
            "mean": round_or_none(mean_val),
            "std": 0.0,
            "z_threshold": threshold,
            "outlier_count": 0,
            "outlier_percentage": 0.0,
            "sample_outliers": [],
        }

    z_scores = (values - mean_val) / std_val
    mask = np.abs(z_scores) > threshold
    outlier_idx = indices[mask]
    outlier_vals = values[mask]
    outlier_z = z_scores[mask]
    outlier_count = int(outlier_vals.size)
    outlier_pct = round((outlier_count / n) * 100.0, 2) if n > 0 else 0.0

    order = np.argsort(-np.abs(outlier_z))[:MAX_OUTLIER_SAMPLES]
    samples = [
        {
            "row_index": int(outlier_idx[pos]),
            "value": round_or_none(outlier_vals[pos]),
            "z_score": round_or_none(outlier_z[pos]),
        }
        for pos in order
    ]

    return {
        "applicable": True,
        "reason": None,
        "mean": round_or_none(mean_val),
        "std": round_or_none(std_val),
        "z_threshold": threshold,
        "outlier_count": outlier_count,
        "outlier_percentage": outlier_pct,
        "sample_outliers": samples,
    }


def compute_outlier_analysis(
    df: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    method: str = "both",
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> dict[str, Any]:
    """Identify statistical outlier candidates across numerical columns without mutating data."""
    if method not in SUPPORTED_OUTLIER_METHODS:
        raise EDAParameterError(
            f"Unsupported outlier method '{method}'. Choose from: "
            f"{', '.join(SUPPORTED_OUTLIER_METHODS)}."
        )
    if iqr_multiplier < MIN_IQR_MULTIPLIER or iqr_multiplier > MAX_IQR_MULTIPLIER:
        raise EDAParameterError(
            f"iqr_multiplier must be between {MIN_IQR_MULTIPLIER} and {MAX_IQR_MULTIPLIER}."
        )
    if z_threshold < MIN_Z_THRESHOLD or z_threshold > MAX_Z_THRESHOLD:
        raise EDAParameterError(
            f"z_threshold must be between {MIN_Z_THRESHOLD} and {MAX_Z_THRESHOLD}."
        )

    all_numeric_cols = [
        str(col)
        for idx, col in enumerate(df.columns)
        if detect_detailed_column_type(df.iloc[:, idx])[0] == "numerical"
    ]

    if columns is not None:
        ensure_columns_exist(df, columns)
        non_numeric = [c for c in columns if c not in all_numeric_cols]
        if non_numeric:
            raise EDACompatibilityError(
                "Outlier detection requires numerical columns; non-numerical columns provided: "
                + ", ".join(non_numeric)
                + "."
            )
        selected = list(dict.fromkeys(columns))[:MAX_OUTLIER_COLUMNS]
        columns_truncated = len(dict.fromkeys(columns)) > MAX_OUTLIER_COLUMNS
    else:
        selected = all_numeric_cols[:MAX_OUTLIER_COLUMNS]
        columns_truncated = len(all_numeric_cols) > MAX_OUTLIER_COLUMNS

    column_results: list[dict[str, Any]] = []
    for col in selected:
        series = get_column_series(df, col)
        indices, values, missing_count, non_finite_count = _extract_indexed_finite_numeric(series)

        entry: dict[str, Any] = {
            "column": col,
            "valid_finite_count": int(values.size),
            "missing_count": missing_count,
            "non_finite_count": non_finite_count,
            "iqr": None,
            "zscore": None,
            "skewness_note": None,
        }

        if values.size >= 3:
            skew_val = pd.Series(values).skew()
            rounded_skew = round_or_none(skew_val)
            if rounded_skew is not None and abs(rounded_skew) >= 1.0:
                entry["skewness_note"] = (
                    f"Distribution is strongly skewed (skewness={rounded_skew}); "
                    "symmetric Z-score and standard IQR bounds may flag valid tail values."
                )

        if method in ("iqr", "both"):
            entry["iqr"] = _compute_iqr_for_column(indices, values, iqr_multiplier)
        if method in ("zscore", "both"):
            entry["zscore"] = _compute_zscore_for_column(indices, values, z_threshold)

        column_results.append(entry)

    return {
        "method": method,
        "parameters": {
            "iqr_multiplier": iqr_multiplier,
            "z_threshold": z_threshold,
            "max_sample_outliers_per_column": MAX_OUTLIER_SAMPLES,
        },
        "analyzed_columns": selected,
        "total_numeric_columns": len(all_numeric_cols),
        "columns_truncated": columns_truncated,
        "columns": column_results,
        "limitations": {
            "iqr": (
                "IQR fences (Q1 - k*IQR, Q3 + k*IQR) are distribution-free and resist extreme "
                "values, but can flag many legitimate observations in skewed or discrete data."
            ),
            "zscore": (
                "Z-scores assume an approximately symmetric, bell-shaped distribution and use "
                "sample mean and standard deviation (ddof=1), which are themselves sensitive to "
                "extreme values and undefined for constant columns."
            ),
            "general": (
                "Statistically unusual observations are candidates for domain investigation, "
                "not necessarily erroneous records. Exploratory analysis never removes or "
                "modifies outliers."
            ),
        },
    }
