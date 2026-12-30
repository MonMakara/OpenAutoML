"""Extended descriptive statistics for numerical, categorical, datetime, and boolean columns.

Statistical conventions:
- All statistics are computed strictly on non-null (and for numerical columns, finite)
  observations without mutating the input DataFrame or imputing missing values.
- Variance and standard deviation use sample estimators (`ddof=1`, N - 1 denominator)
  and are explicitly undefined (`None` with reason) when fewer than 2 finite values exist.
- Skewness uses the adjusted Fisher-Pearson sample skewness (G1, requires >= 3 finite
  values and non-zero variance).
- Excess kurtosis uses Fisher's unbiased sample excess kurtosis (G2, normal = 0,
  requires >= 4 finite values and non-zero variance).
- Percentages for categorical/boolean frequencies use `valid_count` as denominator;
  missing percentage uses total rows (`len(series)`).
"""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    DEFAULT_TOP_CATEGORIES,
    EDAParameterError,
    extract_finite_numeric,
    get_column_series,
    round_or_none,
)

DEFAULT_PERCENTILES: tuple[float, ...] = (5.0, 25.0, 50.0, 75.0, 95.0)
MAX_PERCENTILES = 15
VALID_TIME_INTERVALS = frozenset({"auto", "day", "week", "month", "year"})


def _validate_percentiles(percentiles: list[float] | tuple[float, ...] | None) -> list[float]:
    if percentiles is None:
        return list(DEFAULT_PERCENTILES)
    if len(percentiles) > MAX_PERCENTILES:
        raise EDAParameterError(f"At most {MAX_PERCENTILES} percentiles may be requested.")
    validated: list[float] = []
    for p in percentiles:
        val = float(p)
        if not np.isfinite(val) or val < 0.0 or val > 100.0:
            raise EDAParameterError(f"Percentile must be between 0 and 100, got {p!r}.")
        validated.append(val)
    return validated


def _format_percentile_key(p: float) -> str:
    return f"p{int(p)}" if float(p).is_integer() else f"p{p:g}"


def _choose_time_interval(min_ts: pd.Timestamp, max_ts: pd.Timestamp, requested: str) -> str:
    if requested != "auto":
        return requested
    span_days = max((max_ts - min_ts).days, 0)
    if span_days <= 45:
        return "day"
    if span_days <= 180:
        return "week"
    if span_days <= 365 * 4:
        return "month"
    return "year"


def _bucket_datetime_series(parsed: pd.Series, interval: str) -> list[dict[str, Any]]:
    if interval == "day":
        labels = parsed.dt.strftime("%Y-%m-%d")
    elif interval == "week":
        labels = parsed.dt.to_period("W").astype(str)
    elif interval == "month":
        labels = parsed.dt.strftime("%Y-%m")
    else:
        labels = parsed.dt.strftime("%Y")

    counts = labels.value_counts().sort_index()
    return [{"period": str(period), "count": int(count)} for period, count in counts.items()]


def compute_numerical_descriptive(
    series: pd.Series,
    *,
    percentiles: list[float] | tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Compute extended sample descriptive statistics for a numerical series."""
    pct_list = _validate_percentiles(percentiles)
    total_rows = int(len(series))
    finite, missing_count, non_finite_count = extract_finite_numeric(series)
    valid_count = total_rows - missing_count
    finite_count = int(finite.size)

    undefined_reasons: dict[str, str] = {}
    percentile_values: dict[str, float | None] = {}

    if finite_count == 0:
        for p in pct_list:
            percentile_values[_format_percentile_key(p)] = None
        undefined_reasons["summary"] = "No finite numerical observations available."
        return {
            "total_rows": total_rows,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "missing_percentage": round((missing_count / total_rows) * 100, 2)
            if total_rows > 0
            else 0.0,
            "finite_count": 0,
            "non_finite_count": non_finite_count,
            "min": None,
            "max": None,
            "range": None,
            "mean": None,
            "median": None,
            "mode": None,
            "mode_count": 0,
            "variance": None,
            "std": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "skewness": None,
            "excess_kurtosis": None,
            "percentiles": percentile_values,
            "undefined_reasons": undefined_reasons,
        }

    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    mean_val = float(np.mean(finite))
    median_val = float(np.median(finite))
    q1_val = float(np.percentile(finite, 25))
    q3_val = float(np.percentile(finite, 75))
    iqr_val = q3_val - q1_val

    # Mode over finite values
    finite_series = pd.Series(finite)
    vc = finite_series.value_counts()
    mode_val = float(vc.index[0])
    mode_count = int(vc.iloc[0])

    for p in pct_list:
        percentile_values[_format_percentile_key(p)] = round_or_none(np.percentile(finite, p))

    variance_val: float | None = None
    std_val: float | None = None
    skewness_val: float | None = None
    kurtosis_val: float | None = None

    if finite_count >= 2:
        raw_var = float(np.var(finite, ddof=1))
        variance_val = round_or_none(raw_var)
        std_val = round_or_none(float(np.std(finite, ddof=1)))
    else:
        raw_var = 0.0
        undefined_reasons["variance"] = "Requires at least 2 finite observations (sample ddof=1)."
        undefined_reasons["std"] = "Requires at least 2 finite observations (sample ddof=1)."

    if finite_count < 3:
        undefined_reasons["skewness"] = "Requires at least 3 finite observations."
    elif raw_var == 0.0:
        undefined_reasons["skewness"] = "Undefined for constant values (zero variance)."
    else:
        skewness_val = round_or_none(finite_series.skew())

    if finite_count < 4:
        undefined_reasons["excess_kurtosis"] = "Requires at least 4 finite observations."
    elif raw_var == 0.0:
        undefined_reasons["excess_kurtosis"] = "Undefined for constant values (zero variance)."
    else:
        kurtosis_val = round_or_none(finite_series.kurt())

    return {
        "total_rows": total_rows,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": round((missing_count / total_rows) * 100, 2)
        if total_rows > 0
        else 0.0,
        "finite_count": finite_count,
        "non_finite_count": non_finite_count,
        "min": round_or_none(min_val),
        "max": round_or_none(max_val),
        "range": round_or_none(max_val - min_val),
        "mean": round_or_none(mean_val),
        "median": round_or_none(median_val),
        "mode": round_or_none(mode_val),
        "mode_count": mode_count,
        "variance": variance_val,
        "std": std_val,
        "q1": round_or_none(q1_val),
        "q3": round_or_none(q3_val),
        "iqr": round_or_none(iqr_val),
        "skewness": skewness_val,
        "excess_kurtosis": kurtosis_val,
        "percentiles": percentile_values,
        "undefined_reasons": undefined_reasons,
    }


def compute_categorical_descriptive(
    series: pd.Series,
    *,
    top_n: int = DEFAULT_TOP_CATEGORIES,
) -> dict[str, Any]:
    """Compute frequency and cardinality statistics for a categorical/text/unknown series."""
    total_rows = int(len(series))
    missing_count = int(series.isna().sum())
    valid_count = total_rows - missing_count

    if valid_count == 0:
        return {
            "total_rows": total_rows,
            "valid_count": 0,
            "missing_count": missing_count,
            "missing_percentage": round((missing_count / total_rows) * 100, 2)
            if total_rows > 0
            else 0.0,
            "unique_count": 0,
            "cardinality": 0,
            "most_frequent_value": None,
            "most_frequent_count": 0,
            "most_frequent_percentage": 0.0,
            "top_categories": [],
        }

    stringified = series.dropna().map(str)
    counts = stringified.value_counts()
    unique_count = int(len(counts))
    top_val = str(counts.index[0])
    top_count = int(counts.iloc[0])

    top_categories = [
        {
            "value": str(label),
            "count": int(cnt),
            "percentage": round((int(cnt) / valid_count) * 100, 2),
        }
        for label, cnt in counts.head(top_n).items()
    ]

    return {
        "total_rows": total_rows,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": round((missing_count / total_rows) * 100, 2)
        if total_rows > 0
        else 0.0,
        "unique_count": unique_count,
        "cardinality": unique_count,
        "most_frequent_value": top_val,
        "most_frequent_count": top_count,
        "most_frequent_percentage": round((top_count / valid_count) * 100, 2),
        "top_categories": top_categories,
    }


def compute_datetime_descriptive(
    series: pd.Series,
    *,
    interval: str = "auto",
) -> dict[str, Any]:
    """Compute range, missingness, uniqueness, and time-bucket counts for datetime series."""
    if interval not in VALID_TIME_INTERVALS:
        allowed = ", ".join(sorted(VALID_TIME_INTERVALS))
        raise EDAParameterError(f"Unsupported time interval {interval!r}. Allowed: {allowed}.")

    total_rows = int(len(series))
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    parsed = pd.to_datetime(non_null, format="mixed", errors="coerce").dropna()
    valid_count = int(len(parsed))
    unparseable_count = int(len(non_null) - valid_count)

    if valid_count == 0:
        return {
            "total_rows": total_rows,
            "valid_count": 0,
            "missing_count": missing_count,
            "unparseable_count": unparseable_count,
            "unique_count": 0,
            "earliest": None,
            "latest": None,
            "date_range_days": None,
            "interval": interval,
            "interval_counts": [],
        }

    earliest = pd.Timestamp(parsed.min())
    latest = pd.Timestamp(parsed.max())
    chosen_interval = _choose_time_interval(earliest, latest, interval)

    return {
        "total_rows": total_rows,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "unparseable_count": unparseable_count,
        "unique_count": int(parsed.nunique()),
        "earliest": earliest.isoformat(),
        "latest": latest.isoformat(),
        "date_range_days": round((latest - earliest).total_seconds() / 86400.0, 2),
        "interval": chosen_interval,
        "interval_counts": _bucket_datetime_series(parsed, chosen_interval),
    }


def compute_boolean_descriptive(series: pd.Series) -> dict[str, Any]:
    """Compute true/false counts and proportions for a boolean series."""
    total_rows = int(len(series))
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    true_count = int(sum(1 for val in non_null.tolist() if bool(val) is True))
    false_count = int(len(non_null) - true_count)
    valid_count = true_count + false_count

    return {
        "total_rows": total_rows,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": round((missing_count / total_rows) * 100, 2)
        if total_rows > 0
        else 0.0,
        "true_count": true_count,
        "false_count": false_count,
        "true_percentage": round((true_count / valid_count) * 100, 2) if valid_count > 0 else 0.0,
        "false_percentage": round((false_count / valid_count) * 100, 2) if valid_count > 0 else 0.0,
    }


def compute_column_descriptive(
    df: pd.DataFrame,
    column: str,
    *,
    percentiles: list[float] | tuple[float, ...] | None = None,
    top_n: int = DEFAULT_TOP_CATEGORIES,
    time_interval: str = "auto",
) -> dict[str, Any]:
    """Compute type-appropriate extended descriptive statistics for a single column."""
    series = get_column_series(df, column)
    detected_type, has_mixed_types = detect_detailed_column_type(series)

    if detected_type == "numerical":
        stats = compute_numerical_descriptive(series, percentiles=percentiles)
    elif detected_type == "boolean":
        stats = compute_boolean_descriptive(series)
    elif detected_type == "datetime":
        stats = compute_datetime_descriptive(series, interval=time_interval)
    else:
        stats = compute_categorical_descriptive(series, top_n=top_n)

    return {
        "column": column,
        "dtype": str(series.dtype),
        "detected_type": detected_type,
        "has_mixed_types": has_mixed_types,
        "statistics": stats,
    }
