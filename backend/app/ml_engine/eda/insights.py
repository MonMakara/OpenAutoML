"""Deterministic, rule-based statistical insight engine for Exploratory Data Analysis."""

from typing import Any

import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import EDAParameterError, ensure_columns_exist
from app.ml_engine.eda.correlation import (
    DEFAULT_CORRELATION_THRESHOLD,
    compute_correlation_analysis,
)
from app.ml_engine.eda.descriptive import compute_numerical_descriptive
from app.ml_engine.eda.missing_values import compute_missing_value_analysis
from app.ml_engine.eda.outliers import DEFAULT_IQR_MULTIPLIER, compute_outlier_analysis
from app.ml_engine.eda.target import SEVERE_IMBALANCE_RATIO, compute_target_exploration

INSIGHT_THRESHOLDS: dict[str, Any] = {
    "high_missing_percentage": 20.0,
    "skewness_abs": 1.0,
    "correlation_abs": DEFAULT_CORRELATION_THRESHOLD,
    "high_cardinality_min_unique": 50,
    "high_cardinality_ratio": 0.8,
    "high_cardinality_min_rows": 20,
    "outlier_iqr_percentage": 5.0,
    "target_imbalance_ratio": SEVERE_IMBALANCE_RATIO,
}

MAX_CORRELATION_INSIGHTS = 10
MAX_OUTLIER_INSIGHTS = 10


def _make_insight(
    *,
    insight_id: str,
    category: str,
    scope: str,
    columns: list[str],
    title: str,
    observation: str,
    measurements: dict[str, Any],
    threshold: dict[str, Any] | None,
    limitation: str,
) -> dict[str, Any]:
    return {
        "id": insight_id,
        "category": category,
        "scope": scope,
        "columns": columns,
        "title": title,
        "observation": observation,
        "measurements": measurements,
        "threshold": threshold,
        "limitation": limitation,
    }


def compute_statistical_insights(
    df: pd.DataFrame,
    *,
    target_column: str | None = None,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    skewness_threshold: float = 1.0,
) -> dict[str, Any]:
    """Generate deterministic rule-based statistical observations from verified EDA metrics."""
    if correlation_threshold < 0.1 or correlation_threshold > 0.99:
        raise EDAParameterError("correlation_threshold must be between 0.1 and 0.99.")
    if skewness_threshold < 0.5 or skewness_threshold > 10.0:
        raise EDAParameterError("skewness_threshold must be between 0.5 and 10.0.")
    if target_column is not None:
        ensure_columns_exist(df, [target_column])

    row_count = int(len(df))
    insights: list[dict[str, Any]] = []

    # 1. Duplicate rows (factual observation).
    dup_count = int(df.duplicated().sum()) if row_count > 0 else 0
    if dup_count > 0:
        dup_pct = round((dup_count / row_count) * 100.0, 2)
        insights.append(
            _make_insight(
                insight_id="dataset_duplicate_rows",
                category="factual_observation",
                scope="dataset",
                columns=[],
                title="Exact duplicate rows detected",
                observation=(
                    f"The dataset contains {dup_count:,} exact duplicate row(s) "
                    f"({dup_pct}% of {row_count:,} rows)."
                ),
                measurements={
                    "duplicate_row_count": dup_count,
                    "duplicate_row_percentage": dup_pct,
                    "row_count": row_count,
                },
                threshold=None,
                limitation=(
                    "Duplicate rows may represent legitimate repeated events rather than data "
                    "errors. Verify domain semantics before deduplicating."
                ),
            )
        )

    # 2. Missing value observations.
    missing_report = compute_missing_value_analysis(df, max_matrix_rows=10, max_patterns=5)
    ms = missing_report["summary"]
    if ms["total_missing_cells"] > 0:
        insights.append(
            _make_insight(
                insight_id="dataset_missing_values",
                category="factual_observation",
                scope="dataset",
                columns=[c["name"] for c in missing_report["columns"] if c["missing_count"] > 0],
                title="Missing values present across dataset",
                observation=(
                    f"{ms['columns_with_missing']} column(s) contain missing values totaling "
                    f"{ms['total_missing_cells']:,} cell(s) ({ms['total_missing_percentage']}% of all cells; "
                    f"{ms['rows_with_missing']:,} row(s) affected)."
                ),
                measurements={
                    "total_missing_cells": ms["total_missing_cells"],
                    "total_missing_percentage": ms["total_missing_percentage"],
                    "rows_with_missing": ms["rows_with_missing"],
                    "columns_with_missing": ms["columns_with_missing"],
                },
                threshold=None,
                limitation=(
                    "Missingness may carry domain meaning (for example, 'not applicable'). "
                    "Review missing patterns before deciding on imputation."
                ),
            )
        )

    for col_info in missing_report["columns"]:
        col = col_info["name"]
        pct = col_info["missing_percentage"]
        if row_count > 0 and col_info["missing_count"] == row_count:
            insights.append(
                _make_insight(
                    insight_id=f"col_all_missing_{col}",
                    category="heuristic_warning",
                    scope="column",
                    columns=[col],
                    title=f"Column '{col}' is entirely missing",
                    observation=f"All {row_count:,} row(s) in '{col}' are missing (100%).",
                    measurements={
                        "missing_count": col_info["missing_count"],
                        "missing_percentage": 100.0,
                    },
                    threshold={"metric": "missing_percentage", "operator": "==", "value": 100.0},
                    limitation="Verify whether the source file failed to export values for this field.",
                )
            )
        elif pct >= INSIGHT_THRESHOLDS["high_missing_percentage"]:
            insights.append(
                _make_insight(
                    insight_id=f"col_high_missing_{col}",
                    category="heuristic_warning",
                    scope="column",
                    columns=[col],
                    title=f"High missing rate in '{col}'",
                    observation=(
                        f"Column '{col}' is missing {col_info['missing_count']:,} value(s) ({pct}%)."
                    ),
                    measurements={
                        "missing_count": col_info["missing_count"],
                        "missing_percentage": pct,
                    },
                    threshold={
                        "metric": "missing_percentage",
                        "operator": ">=",
                        "value": INSIGHT_THRESHOLDS["high_missing_percentage"],
                    },
                    limitation=(
                        "This 20% threshold is an exploratory heuristic; high missingness does "
                        "not automatically mean a column should be dropped."
                    ),
                )
            )

        if col_info["non_finite_count"] > 0:
            insights.append(
                _make_insight(
                    insight_id=f"col_non_finite_{col}",
                    category="heuristic_warning",
                    scope="column",
                    columns=[col],
                    title=f"Non-finite numeric values in '{col}'",
                    observation=(
                        f"Column '{col}' contains {col_info['non_finite_count']:,} non-finite "
                        "value(s) (+inf or -inf)."
                    ),
                    measurements={"non_finite_count": col_info["non_finite_count"]},
                    threshold=None,
                    limitation=(
                        "Non-finite values are excluded from EDA summary statistics and may cause "
                        "errors in downstream numerical algorithms if left unhandled."
                    ),
                )
            )

    # 3. Per-column structural and distributional checks.
    for idx, raw_col in enumerate(df.columns):
        col = str(raw_col)
        series = df.iloc[:, idx]
        detected_type, has_mixed_types = detect_detailed_column_type(series)
        non_null = series.dropna()
        valid_count = int(len(non_null))
        unique_count = int(non_null.nunique())

        if valid_count > 0 and unique_count == 1:
            insights.append(
                _make_insight(
                    insight_id=f"col_constant_{col}",
                    category="factual_observation",
                    scope="column",
                    columns=[col],
                    title=f"Zero variance (constant) column '{col}'",
                    observation=(
                        f"Column '{col}' has only 1 unique non-null value across "
                        f"{valid_count:,} valid row(s)."
                    ),
                    measurements={"unique_count": 1, "valid_count": valid_count},
                    threshold={"metric": "unique_count", "operator": "==", "value": 1},
                    limitation=(
                        "Constant columns carry no variation within this dataset snapshot, though "
                        "they might vary in future data."
                    ),
                )
            )

        if has_mixed_types:
            insights.append(
                _make_insight(
                    insight_id=f"col_mixed_types_{col}",
                    category="suggested_investigation",
                    scope="column",
                    columns=[col],
                    title=f"Mixed data types in '{col}'",
                    observation=f"Column '{col}' contains values from multiple scalar types.",
                    measurements={"detected_type": detected_type, "valid_count": valid_count},
                    threshold=None,
                    limitation=(
                        "Mixed types often indicate inconsistent formatting (for example, numeric "
                        "strings mixed with labels) and should be inspected before preprocessing."
                    ),
                )
            )

        if detected_type == "numerical" and valid_count >= 3 and unique_count > 1:
            num_stats = compute_numerical_descriptive(series)
            skew = num_stats.get("skewness")
            if skew is not None and abs(skew) >= skewness_threshold:
                direction = (
                    "right-skewed (positively skewed)"
                    if skew > 0
                    else "left-skewed (negatively skewed)"
                )
                insights.append(
                    _make_insight(
                        insight_id=f"col_skewed_{col}",
                        category="heuristic_warning",
                        scope="column",
                        columns=[col],
                        title=f"Skewed distribution in '{col}'",
                        observation=(
                            f"Numerical column '{col}' has a {direction} distribution "
                            f"(sample skewness = {skew})."
                        ),
                        measurements={
                            "skewness": skew,
                            "mean": num_stats.get("mean"),
                            "median": num_stats.get("median"),
                        },
                        threshold={
                            "metric": "abs_skewness",
                            "operator": ">=",
                            "value": skewness_threshold,
                        },
                        limitation=(
                            "Skewness is common in real-world quantities (such as income or counts) "
                            "and is not necessarily an error; mean and Z-score metrics are sensitive to skew."
                        ),
                    )
                )

        if (
            detected_type in ("categorical", "text")
            and valid_count >= INSIGHT_THRESHOLDS["high_cardinality_min_rows"]
        ):
            unique_ratio = unique_count / valid_count
            if (
                unique_count >= INSIGHT_THRESHOLDS["high_cardinality_min_unique"]
                or unique_ratio >= INSIGHT_THRESHOLDS["high_cardinality_ratio"]
            ):
                insights.append(
                    _make_insight(
                        insight_id=f"col_high_cardinality_{col}",
                        category="suggested_investigation",
                        scope="column",
                        columns=[col],
                        title=f"High cardinality in '{col}'",
                        observation=(
                            f"Column '{col}' has {unique_count:,} distinct values across "
                            f"{valid_count:,} non-null rows ({round(unique_ratio * 100.0, 1)}% unique)."
                        ),
                        measurements={
                            "unique_count": unique_count,
                            "valid_count": valid_count,
                            "unique_ratio": round(unique_ratio, 4),
                        },
                        threshold={
                            "min_unique": INSIGHT_THRESHOLDS["high_cardinality_min_unique"],
                            "unique_ratio": INSIGHT_THRESHOLDS["high_cardinality_ratio"],
                        },
                        limitation=(
                            "High-cardinality fields may be identifiers, timestamps, or free text "
                            "that expand dimensionality under one-hot encoding."
                        ),
                    )
                )

    # 4. Strong pairwise numerical correlations (heuristic, strictly non-causal).
    corr_report = compute_correlation_analysis(
        df, method="pearson", threshold=correlation_threshold
    )
    for pair in corr_report["high_correlations"][:MAX_CORRELATION_INSIGHTS]:
        r_val = pair["correlation"]
        direction = "positive" if r_val > 0 else "negative"
        col_a, col_b = pair["column_a"], pair["column_b"]
        insights.append(
            _make_insight(
                insight_id=f"pair_corr_{col_a}_{col_b}",
                category="suggested_investigation",
                scope="column_pair",
                columns=[col_a, col_b],
                title=f"Strong {direction} correlation between '{col_a}' and '{col_b}'",
                observation=(
                    f"'{col_a}' and '{col_b}' have a strong {direction} Pearson correlation "
                    f"(r = {r_val}, n = {pair['valid_count']:,} valid pairs)."
                ),
                measurements={
                    "pearson_r": r_val,
                    "valid_pair_count": pair["valid_count"],
                },
                threshold={
                    "metric": "abs_pearson_r",
                    "operator": ">=",
                    "value": correlation_threshold,
                },
                limitation=(
                    "Correlation measures linear association only; it does not imply causation, "
                    "does not guarantee predictive usefulness, and does not automatically justify "
                    "removing either feature."
                ),
            )
        )

    # 5. Outlier candidates (IQR heuristic, capped).
    outlier_report = compute_outlier_analysis(
        df, method="iqr", iqr_multiplier=DEFAULT_IQR_MULTIPLIER
    )
    outlier_added = 0
    for col_out in outlier_report["columns"]:
        if outlier_added >= MAX_OUTLIER_INSIGHTS:
            break
        iqr_info = col_out.get("iqr")
        if (
            iqr_info
            and iqr_info.get("applicable")
            and iqr_info["outlier_count"] > 0
            and iqr_info["outlier_percentage"] >= INSIGHT_THRESHOLDS["outlier_iqr_percentage"]
        ):
            col = col_out["column"]
            insights.append(
                _make_insight(
                    insight_id=f"col_outliers_{col}",
                    category="suggested_investigation",
                    scope="column",
                    columns=[col],
                    title=f"Notable IQR outlier candidates in '{col}'",
                    observation=(
                        f"Column '{col}' has {iqr_info['outlier_count']:,} observation(s) "
                        f"({iqr_info['outlier_percentage']}%) outside the {DEFAULT_IQR_MULTIPLIER}x IQR "
                        f"fences [{iqr_info['lower_bound']}, {iqr_info['upper_bound']}]."
                    ),
                    measurements={
                        "outlier_count": iqr_info["outlier_count"],
                        "outlier_percentage": iqr_info["outlier_percentage"],
                        "lower_bound": iqr_info["lower_bound"],
                        "upper_bound": iqr_info["upper_bound"],
                    },
                    threshold={
                        "metric": "iqr_outlier_percentage",
                        "operator": ">=",
                        "value": INSIGHT_THRESHOLDS["outlier_iqr_percentage"],
                        "iqr_multiplier": DEFAULT_IQR_MULTIPLIER,
                    },
                    limitation=(
                        "Statistical outlier candidates are not necessarily data errors; they "
                        "may represent valid extreme events or heavy-tailed distributions."
                    ),
                )
            )
            outlier_added += 1

    # 6. Optional target-specific insights.
    if target_column is not None:
        target_report = compute_target_exploration(df, target_column)
        for idx_w, warning in enumerate(target_report["warnings"]):
            insights.append(
                _make_insight(
                    insight_id=f"target_{warning['code']}_{idx_w}",
                    category="heuristic_warning",
                    scope="column",
                    columns=[target_column],
                    title=f"Target review: {warning['code'].replace('_', ' ')}",
                    observation=warning["message"],
                    measurements={
                        "target_column": target_column,
                        "suggested_task_type": target_report["suggested_task_type"],
                        "missing_count": target_report["missing_count"],
                        "unique_count": target_report["unique_count"],
                    },
                    threshold=(
                        {
                            "metric": "imbalance_ratio",
                            "operator": ">=",
                            "value": SEVERE_IMBALANCE_RATIO,
                        }
                        if warning["code"] == "severe_class_imbalance"
                        else None
                    ),
                    limitation=(
                        "Target suitability depends on your problem formulation and domain; "
                        "exploratory checks do not automatically configure modeling or resample data."
                    ),
                )
            )

    counts_by_category = {
        "factual_observation": sum(1 for i in insights if i["category"] == "factual_observation"),
        "heuristic_warning": sum(1 for i in insights if i["category"] == "heuristic_warning"),
        "suggested_investigation": sum(
            1 for i in insights if i["category"] == "suggested_investigation"
        ),
    }

    return {
        "total_insights": len(insights),
        "counts_by_category": counts_by_category,
        "target_column": target_column,
        "thresholds": {
            **INSIGHT_THRESHOLDS,
            "correlation_abs": correlation_threshold,
            "skewness_abs": skewness_threshold,
        },
        "insights": insights,
        "disclaimer": (
            "Insights are generated deterministically from verified summary statistics and "
            "transparent exploratory heuristics. They do not imply causation, diagnose bias or "
            "fairness, or guarantee predictive model performance, and no dataset values are modified."
        ),
    }
