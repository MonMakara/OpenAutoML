"""Univariate exploratory analysis returning visualization-ready strict JSON payloads."""

import math
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    DEFAULT_TOP_CATEGORIES,
    MAX_HISTOGRAM_BINS,
    MAX_TOP_CATEGORIES,
    MIN_HISTOGRAM_BINS,
    MIN_TOP_CATEGORIES,
    EDAParameterError,
    SamplingMetadata,
    extract_finite_numeric,
    get_column_series,
    round_or_none,
)
from app.ml_engine.eda.descriptive import (
    compute_boolean_descriptive,
    compute_categorical_descriptive,
    compute_datetime_descriptive,
    compute_numerical_descriptive,
)

_MAX_BOXPLOT_OUTLIER_SAMPLE = 50


def _resolve_bin_count(finite_count: int, requested_bins: int | None) -> int:
    if requested_bins is not None:
        if requested_bins < MIN_HISTOGRAM_BINS or requested_bins > MAX_HISTOGRAM_BINS:
            raise EDAParameterError(
                f"bins must be between {MIN_HISTOGRAM_BINS} and {MAX_HISTOGRAM_BINS}, "
                f"got {requested_bins}."
            )
        return requested_bins
    if finite_count <= 1:
        return 1
    # Sturges' rule clamped to an interpretable interactive range [5, 25].
    sturges = int(math.ceil(math.log2(finite_count) + 1))
    return max(5, min(sturges, 25))


def _build_numerical_univariate(
    series: pd.Series,
    *,
    bins: int | None,
    percentiles: list[float] | None,
) -> dict[str, Any]:
    stats = compute_numerical_descriptive(series, percentiles=percentiles)
    finite, missing_count, non_finite_count = extract_finite_numeric(series)
    finite_count = int(finite.size)

    if finite_count == 0:
        return {
            "compatible_charts": ["histogram", "box_plot"],
            "default_chart": "histogram",
            "missing_count": missing_count,
            "non_finite_count": non_finite_count,
            "histogram": {"bin_count": 0, "bins": []},
            "box_plot": None,
            "statistics": stats,
        }

    min_val = float(np.min(finite))
    max_val = float(np.max(finite))

    if min_val == max_val:
        hist_bins = [
            {
                "bin_start": round_or_none(min_val),
                "bin_end": round_or_none(max_val),
                "label": f"{round_or_none(min_val)}",
                "count": finite_count,
                "percentage": 100.0,
            }
        ]
    else:
        resolved_bins = _resolve_bin_count(finite_count, bins)
        counts, edges = np.histogram(finite, bins=resolved_bins)
        hist_bins = []
        for idx, count in enumerate(counts):
            start = round_or_none(edges[idx])
            end = round_or_none(edges[idx + 1])
            hist_bins.append(
                {
                    "bin_start": start,
                    "bin_end": end,
                    "label": f"{start} – {end}",
                    "count": int(count),
                    "percentage": round((int(count) / finite_count) * 100, 2),
                }
            )

    q1 = float(np.percentile(finite, 25))
    median = float(np.median(finite))
    q3 = float(np.percentile(finite, 75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    inliers = finite[(finite >= lower_fence) & (finite <= upper_fence)]
    outliers = finite[(finite < lower_fence) | (finite > upper_fence)]

    lower_whisker = float(np.min(inliers)) if inliers.size > 0 else min_val
    upper_whisker = float(np.max(inliers)) if inliers.size > 0 else max_val

    if outliers.size > _MAX_BOXPLOT_OUTLIER_SAMPLE:
        step = max(1, outliers.size // _MAX_BOXPLOT_OUTLIER_SAMPLE)
        outlier_sample = [
            round_or_none(val) for val in np.sort(outliers)[::step][:_MAX_BOXPLOT_OUTLIER_SAMPLE]
        ]
    else:
        outlier_sample = [round_or_none(val) for val in np.sort(outliers)]

    return {
        "compatible_charts": ["histogram", "box_plot"],
        "default_chart": "histogram",
        "missing_count": missing_count,
        "non_finite_count": non_finite_count,
        "histogram": {"bin_count": len(hist_bins), "bins": hist_bins},
        "box_plot": {
            "min": round_or_none(min_val),
            "lower_whisker": round_or_none(lower_whisker),
            "q1": round_or_none(q1),
            "median": round_or_none(median),
            "q3": round_or_none(q3),
            "upper_whisker": round_or_none(upper_whisker),
            "max": round_or_none(max_val),
            "iqr": round_or_none(iqr),
            "outlier_count": int(outliers.size),
            "outlier_sample": outlier_sample,
        },
        "statistics": stats,
    }


def _build_categorical_univariate(series: pd.Series, *, top_n: int) -> dict[str, Any]:
    if top_n < MIN_TOP_CATEGORIES or top_n > MAX_TOP_CATEGORIES:
        raise EDAParameterError(
            f"top_n must be between {MIN_TOP_CATEGORIES} and {MAX_TOP_CATEGORIES}, got {top_n}."
        )

    stats = compute_categorical_descriptive(series, top_n=top_n)
    valid_count = stats["valid_count"]
    missing_count = stats["missing_count"]

    if valid_count == 0:
        return {
            "compatible_charts": ["bar_chart"],
            "default_chart": "bar_chart",
            "missing_count": missing_count,
            "bar_chart": [],
            "cardinality": {
                "unique_count": 0,
                "displayed_categories": 0,
                "grouped_other_categories": 0,
            },
            "statistics": stats,
        }

    stringified = series.dropna().map(str)
    counts = stringified.value_counts()
    unique_count = int(len(counts))
    top_slice = counts.head(top_n)
    bars = [
        {
            "label": str(label),
            "count": int(cnt),
            "percentage": round((int(cnt) / valid_count) * 100, 2),
            "is_other": False,
        }
        for label, cnt in top_slice.items()
    ]

    grouped_other_categories = max(0, unique_count - len(top_slice))
    if grouped_other_categories > 0:
        other_count = int(counts.iloc[top_n:].sum())
        bars.append(
            {
                "label": f"Other ({grouped_other_categories} categories)",
                "count": other_count,
                "percentage": round((other_count / valid_count) * 100, 2),
                "is_other": True,
            }
        )

    return {
        "compatible_charts": ["bar_chart"],
        "default_chart": "bar_chart",
        "missing_count": missing_count,
        "bar_chart": bars,
        "cardinality": {
            "unique_count": unique_count,
            "displayed_categories": len(top_slice),
            "grouped_other_categories": grouped_other_categories,
        },
        "statistics": stats,
    }


def _build_boolean_univariate(series: pd.Series) -> dict[str, Any]:
    stats = compute_boolean_descriptive(series)
    bars = [
        {
            "label": "True",
            "count": stats["true_count"],
            "percentage": stats["true_percentage"],
            "is_other": False,
        },
        {
            "label": "False",
            "count": stats["false_count"],
            "percentage": stats["false_percentage"],
            "is_other": False,
        },
    ]
    return {
        "compatible_charts": ["bar_chart"],
        "default_chart": "bar_chart",
        "missing_count": stats["missing_count"],
        "bar_chart": bars,
        "statistics": stats,
    }


def _build_datetime_univariate(series: pd.Series, *, time_interval: str) -> dict[str, Any]:
    stats = compute_datetime_descriptive(series, interval=time_interval)
    return {
        "compatible_charts": ["line_chart", "bar_chart"],
        "default_chart": "line_chart",
        "missing_count": stats["missing_count"],
        "time_series": {
            "interval": stats["interval"],
            "points": stats["interval_counts"],
        },
        "statistics": stats,
    }


def compute_univariate_analysis(
    df: pd.DataFrame,
    column: str,
    *,
    bins: int | None = None,
    top_n: int = DEFAULT_TOP_CATEGORIES,
    time_interval: str = "auto",
    percentiles: list[float] | None = None,
) -> dict[str, Any]:
    """Compute visualization-ready univariate analysis for a single dataset column."""
    series = get_column_series(df, column)
    detected_type, has_mixed_types = detect_detailed_column_type(series)
    row_count = int(len(df))

    if detected_type == "numerical":
        payload = _build_numerical_univariate(series, bins=bins, percentiles=percentiles)
    elif detected_type == "boolean":
        payload = _build_boolean_univariate(series)
    elif detected_type == "datetime":
        payload = _build_datetime_univariate(series, time_interval=time_interval)
    else:
        payload = _build_categorical_univariate(series, top_n=top_n)

    sampling = SamplingMetadata(
        sampled=False,
        original_count=row_count,
        analyzed_count=row_count,
    )

    return {
        "column": column,
        "dtype": str(series.dtype),
        "detected_type": detected_type,
        "has_mixed_types": has_mixed_types,
        "sampling": sampling.to_dict(),
        **payload,
    }
