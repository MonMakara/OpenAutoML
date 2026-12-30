"""Bivariate relationship analysis for pairs of dataset columns (read-only)."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    DEFAULT_MAX_GROUPS,
    DEFAULT_MAX_SCATTER_POINTS,
    MAX_GROUPS,
    MAX_SCATTER_POINTS,
    EDACompatibilityError,
    EDAParameterError,
    SamplingMetadata,
    deterministic_sample_df,
    get_column_series,
    round_or_none,
)
from app.ml_engine.eda.descriptive import VALID_TIME_INTERVALS, _choose_time_interval

VALID_AGGREGATIONS = frozenset({"mean", "median", "sum", "min", "max"})
_CATEGORICAL_LIKE = frozenset({"categorical", "boolean", "text", "unknown"})


def _analyze_num_vs_num(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    max_points: int,
) -> dict[str, Any]:
    if max_points < 10 or max_points > MAX_SCATTER_POINTS:
        raise EDAParameterError(
            f"max_points must be between 10 and {MAX_SCATTER_POINTS}, got {max_points}."
        )

    x_num = pd.to_numeric(get_column_series(df, x_col), errors="coerce")
    y_num = pd.to_numeric(get_column_series(df, y_col), errors="coerce")
    pair_df = pd.DataFrame({"x": x_num, "y": y_num})
    finite_mask = np.isfinite(pair_df["x"]) & np.isfinite(pair_df["y"])
    valid_df = pair_df.loc[finite_mask]

    total_rows = int(len(df))
    valid_count = int(len(valid_df))
    dropped_count = total_rows - valid_count

    pearson_val: float | None = None
    spearman_val: float | None = None
    undefined_reasons: dict[str, str] = {}

    if valid_count < 2:
        reason = "Requires at least 2 finite paired observations."
        undefined_reasons["pearson"] = reason
        undefined_reasons["spearman"] = reason
    else:
        x_const = float(valid_df["x"].nunique()) <= 1
        y_const = float(valid_df["y"].nunique()) <= 1
        if x_const or y_const:
            reason = "Correlation is undefined when one or both columns are constant."
            undefined_reasons["pearson"] = reason
            undefined_reasons["spearman"] = reason
        else:
            pearson_val = round_or_none(valid_df["x"].corr(valid_df["y"], method="pearson"))
            spearman_val = round_or_none(valid_df["x"].corr(valid_df["y"], method="spearman"))

    sampled_df, sampling = deterministic_sample_df(
        valid_df,
        max_rows=max_points,
        reason="scatter plot point cap",
    )
    points = [
        {"x": round_or_none(row.x), "y": round_or_none(row.y)}
        for row in sampled_df.itertuples(index=False)
    ]

    return {
        "relationship_type": "numerical_vs_numerical",
        "compatible_charts": ["scatter_plot"],
        "default_chart": "scatter_plot",
        "valid_count": valid_count,
        "dropped_missing_or_non_finite": dropped_count,
        "pearson_correlation": pearson_val,
        "spearman_correlation": spearman_val,
        "undefined_reasons": undefined_reasons,
        "points": points,
        "sampling": sampling.to_dict(),
        "note": (
            "Correlations are calculated over all valid finite pairs. "
            "Correlation measures association only and does not imply causation."
        ),
    }


def _analyze_num_vs_cat(
    df: pd.DataFrame,
    num_col: str,
    cat_col: str,
    *,
    max_groups: int,
) -> dict[str, Any]:
    if max_groups < 2 or max_groups > MAX_GROUPS:
        raise EDAParameterError(f"max_groups must be between 2 and {MAX_GROUPS}, got {max_groups}.")

    num_series = pd.to_numeric(get_column_series(df, num_col), errors="coerce")
    cat_series = get_column_series(df, cat_col)
    pair_df = pd.DataFrame({"num": num_series, "cat": cat_series})
    valid_mask = np.isfinite(pair_df["num"]) & pair_df["cat"].notna()
    valid_df = pair_df.loc[valid_mask].copy()
    valid_df["cat"] = valid_df["cat"].map(str)

    valid_count = int(len(valid_df))
    dropped_count = int(len(df)) - valid_count

    if valid_count == 0:
        return {
            "relationship_type": "numerical_vs_categorical",
            "numerical_column": num_col,
            "categorical_column": cat_col,
            "compatible_charts": ["grouped_box_plot", "grouped_bar_chart"],
            "default_chart": "grouped_box_plot",
            "valid_count": 0,
            "dropped_missing_or_non_finite": dropped_count,
            "total_groups": 0,
            "omitted_groups": 0,
            "groups": [],
            "sampling": SamplingMetadata(
                sampled=False, original_count=0, analyzed_count=0
            ).to_dict(),
        }

    group_counts = valid_df["cat"].value_counts()
    total_groups = int(len(group_counts))
    top_group_names = [str(g) for g in group_counts.head(max_groups).index.tolist()]
    omitted_groups = max(0, total_groups - len(top_group_names))

    groups: list[dict[str, Any]] = []
    for grp_name in top_group_names:
        vals = valid_df.loc[valid_df["cat"] == grp_name, "num"].to_numpy(dtype=float)
        cnt = int(vals.size)
        q1 = float(np.percentile(vals, 25))
        med = float(np.median(vals))
        q3 = float(np.percentile(vals, 75))
        iqr = q3 - q1
        inliers = vals[(vals >= q1 - 1.5 * iqr) & (vals <= q3 + 1.5 * iqr)]
        lower_whisker = float(np.min(inliers)) if inliers.size > 0 else float(np.min(vals))
        upper_whisker = float(np.max(inliers)) if inliers.size > 0 else float(np.max(vals))
        std_val = round_or_none(float(np.std(vals, ddof=1))) if cnt >= 2 else None
        groups.append(
            {
                "group": grp_name,
                "count": cnt,
                "min": round_or_none(np.min(vals)),
                "lower_whisker": round_or_none(lower_whisker),
                "q1": round_or_none(q1),
                "median": round_or_none(med),
                "mean": round_or_none(np.mean(vals)),
                "q3": round_or_none(q3),
                "upper_whisker": round_or_none(upper_whisker),
                "max": round_or_none(np.max(vals)),
                "std": std_val,
            }
        )

    return {
        "relationship_type": "numerical_vs_categorical",
        "numerical_column": num_col,
        "categorical_column": cat_col,
        "compatible_charts": ["grouped_box_plot", "grouped_bar_chart"],
        "default_chart": "grouped_box_plot",
        "valid_count": valid_count,
        "dropped_missing_or_non_finite": dropped_count,
        "total_groups": total_groups,
        "omitted_groups": omitted_groups,
        "groups": groups,
        "sampling": SamplingMetadata(
            sampled=False, original_count=valid_count, analyzed_count=valid_count
        ).to_dict(),
    }


def _analyze_cat_vs_cat(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    max_groups: int,
) -> dict[str, Any]:
    if max_groups < 2 or max_groups > MAX_GROUPS:
        raise EDAParameterError(f"max_groups must be between 2 and {MAX_GROUPS}, got {max_groups}.")

    x_s = get_column_series(df, x_col)
    y_s = get_column_series(df, y_col)
    pair_df = pd.DataFrame({"x": x_s, "y": y_s}).dropna()
    valid_count = int(len(pair_df))
    dropped_count = int(len(df)) - valid_count

    if valid_count == 0:
        return {
            "relationship_type": "categorical_vs_categorical",
            "compatible_charts": ["stacked_bar_chart", "grouped_bar_chart"],
            "default_chart": "stacked_bar_chart",
            "valid_count": 0,
            "dropped_missing": dropped_count,
            "x_categories": [],
            "y_categories": [],
            "omitted_x_categories": 0,
            "omitted_y_categories": 0,
            "cells": [],
            "row_totals": {},
            "col_totals": {},
            "sampling": SamplingMetadata(
                sampled=False, original_count=0, analyzed_count=0
            ).to_dict(),
        }

    pair_df["x"] = pair_df["x"].map(str)
    pair_df["y"] = pair_df["y"].map(str)

    x_counts = pair_df["x"].value_counts()
    y_counts = pair_df["y"].value_counts()
    x_cats = [str(v) for v in x_counts.head(max_groups).index.tolist()]
    y_cats = [str(v) for v in y_counts.head(max_groups).index.tolist()]
    omitted_x = max(0, int(len(x_counts)) - len(x_cats))
    omitted_y = max(0, int(len(y_counts)) - len(y_cats))

    filtered = pair_df[pair_df["x"].isin(x_cats) & pair_df["y"].isin(y_cats)]
    ct = pd.crosstab(filtered["x"], filtered["y"]).reindex(
        index=x_cats, columns=y_cats, fill_value=0
    )

    row_totals = {str(x): int(ct.loc[x].sum()) for x in x_cats}
    col_totals = {str(y): int(ct[y].sum()) for y in y_cats}
    cells: list[dict[str, Any]] = []

    for x_val in x_cats:
        r_total = row_totals[x_val]
        for y_val in y_cats:
            cnt = int(ct.loc[x_val, y_val])
            c_total = col_totals[y_val]
            cells.append(
                {
                    "x": x_val,
                    "y": y_val,
                    "count": cnt,
                    "row_percentage": round((cnt / r_total) * 100, 2) if r_total > 0 else 0.0,
                    "col_percentage": round((cnt / c_total) * 100, 2) if c_total > 0 else 0.0,
                }
            )

    return {
        "relationship_type": "categorical_vs_categorical",
        "compatible_charts": ["stacked_bar_chart", "grouped_bar_chart"],
        "default_chart": "stacked_bar_chart",
        "valid_count": valid_count,
        "dropped_missing": dropped_count,
        "x_categories": x_cats,
        "y_categories": y_cats,
        "omitted_x_categories": omitted_x,
        "omitted_y_categories": omitted_y,
        "cells": cells,
        "row_totals": row_totals,
        "col_totals": col_totals,
        "sampling": SamplingMetadata(
            sampled=False, original_count=valid_count, analyzed_count=valid_count
        ).to_dict(),
    }


def _analyze_datetime_vs_num(
    df: pd.DataFrame,
    dt_col: str,
    num_col: str,
    *,
    aggregation: str,
    time_interval: str,
) -> dict[str, Any]:
    if aggregation not in VALID_AGGREGATIONS:
        allowed = ", ".join(sorted(VALID_AGGREGATIONS))
        raise EDAParameterError(f"Unsupported aggregation {aggregation!r}. Allowed: {allowed}.")
    if time_interval not in VALID_TIME_INTERVALS:
        allowed = ", ".join(sorted(VALID_TIME_INTERVALS))
        raise EDAParameterError(f"Unsupported time interval {time_interval!r}. Allowed: {allowed}.")

    dt_parsed = pd.to_datetime(get_column_series(df, dt_col), format="mixed", errors="coerce")
    num_series = pd.to_numeric(get_column_series(df, num_col), errors="coerce")
    pair_df = pd.DataFrame({"dt": dt_parsed, "num": num_series})
    valid_df = pair_df.loc[pair_df["dt"].notna() & np.isfinite(pair_df["num"])].copy()

    valid_count = int(len(valid_df))
    dropped_count = int(len(df)) - valid_count

    if valid_count == 0:
        return {
            "relationship_type": "datetime_vs_numerical",
            "datetime_column": dt_col,
            "numerical_column": num_col,
            "compatible_charts": ["line_chart"],
            "default_chart": "line_chart",
            "aggregation": aggregation,
            "interval": time_interval,
            "valid_count": 0,
            "dropped_missing_or_non_finite": dropped_count,
            "points": [],
            "sampling": SamplingMetadata(
                sampled=False, original_count=0, analyzed_count=0
            ).to_dict(),
        }

    chosen_interval = _choose_time_interval(
        pd.Timestamp(valid_df["dt"].min()),
        pd.Timestamp(valid_df["dt"].max()),
        time_interval,
    )
    if chosen_interval == "day":
        valid_df["period"] = valid_df["dt"].dt.strftime("%Y-%m-%d")
    elif chosen_interval == "week":
        valid_df["period"] = valid_df["dt"].dt.to_period("W").astype(str)
    elif chosen_interval == "month":
        valid_df["period"] = valid_df["dt"].dt.strftime("%Y-%m")
    else:
        valid_df["period"] = valid_df["dt"].dt.strftime("%Y")

    grouped = valid_df.groupby("period", sort=True)["num"].agg([aggregation, "count"])
    points = [
        {
            "period": str(period),
            "value": round_or_none(row[aggregation]),
            "count": int(row["count"]),
        }
        for period, row in grouped.iterrows()
    ]

    return {
        "relationship_type": "datetime_vs_numerical",
        "datetime_column": dt_col,
        "numerical_column": num_col,
        "compatible_charts": ["line_chart"],
        "default_chart": "line_chart",
        "aggregation": aggregation,
        "interval": chosen_interval,
        "valid_count": valid_count,
        "dropped_missing_or_non_finite": dropped_count,
        "points": points,
        "sampling": SamplingMetadata(
            sampled=False, original_count=valid_count, analyzed_count=valid_count
        ).to_dict(),
    }


def compute_bivariate_analysis(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    max_points: int = DEFAULT_MAX_SCATTER_POINTS,
    max_groups: int = DEFAULT_MAX_GROUPS,
    aggregation: str = "mean",
    time_interval: str = "auto",
) -> dict[str, Any]:
    """Compute visualization-ready bivariate analysis between two compatible columns."""
    if x_column == y_column:
        raise EDACompatibilityError(
            "Please select two different columns for bivariate relationship analysis."
        )

    x_series = get_column_series(df, x_column)
    y_series = get_column_series(df, y_column)
    x_type, _ = detect_detailed_column_type(x_series)
    y_type, _ = detect_detailed_column_type(y_series)

    if x_type == "numerical" and y_type == "numerical":
        payload = _analyze_num_vs_num(df, x_column, y_column, max_points=max_points)
    elif x_type == "numerical" and y_type in _CATEGORICAL_LIKE:
        payload = _analyze_num_vs_cat(df, x_column, y_column, max_groups=max_groups)
    elif y_type == "numerical" and x_type in _CATEGORICAL_LIKE:
        payload = _analyze_num_vs_cat(df, y_column, x_column, max_groups=max_groups)
    elif x_type in _CATEGORICAL_LIKE and y_type in _CATEGORICAL_LIKE:
        payload = _analyze_cat_vs_cat(df, x_column, y_column, max_groups=max_groups)
    elif x_type == "datetime" and y_type == "numerical":
        payload = _analyze_datetime_vs_num(
            df, x_column, y_column, aggregation=aggregation, time_interval=time_interval
        )
    elif y_type == "datetime" and x_type == "numerical":
        payload = _analyze_datetime_vs_num(
            df, y_column, x_column, aggregation=aggregation, time_interval=time_interval
        )
    else:
        raise EDACompatibilityError(
            f"Unsupported bivariate column pair: '{x_column}' ({x_type}) vs '{y_column}' ({y_type})."
        )

    return {
        "x_column": x_column,
        "y_column": y_column,
        "x_detected_type": x_type,
        "y_detected_type": y_type,
        **payload,
    }
