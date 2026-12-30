"""Read-only exploratory target variable analysis (no training or resampling)."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    DEFAULT_TOP_CATEGORIES,
    MAX_TOP_CATEGORIES,
    MIN_TOP_CATEGORIES,
    EDAParameterError,
    extract_finite_numeric,
    get_column_series,
    round_or_none,
)
from app.ml_engine.eda.univariate import compute_univariate_analysis

MAX_REGRESSION_FEATURE_RELATIONS = 15
HIGH_CLASS_CARDINALITY_THRESHOLD = 20
NEARLY_UNIQUE_RATIO_THRESHOLD = 0.95
MODERATE_IMBALANCE_RATIO = 1.5
SEVERE_IMBALANCE_RATIO = 3.0


def _is_integer_like(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    return bool(np.all(np.equal(np.mod(values, 1), 0)))


def _suggest_task_type(
    series: pd.Series,
    detected_type: str,
    valid_count: int,
    unique_count: int,
) -> tuple[str, str]:
    """Return `(suggested_task_type, rationale)` strictly as an exploratory suggestion."""
    if valid_count == 0:
        return (
            "review_needed",
            "Column has no non-null values; cannot suggest a modeling task.",
        )
    if unique_count <= 1:
        return (
            "review_needed",
            "Column has only one unique non-null value (constant); unsuitable as a predictive target.",
        )
    if detected_type == "boolean":
        return (
            "classification",
            "Boolean column with two states suggests binary classification.",
        )
    if detected_type in ("categorical", "text"):
        unique_ratio = unique_count / valid_count
        if valid_count >= 10 and unique_ratio >= NEARLY_UNIQUE_RATIO_THRESHOLD:
            return (
                "review_needed",
                "Values are nearly unique per row (resembles an identifier or free text).",
            )
        if unique_count > HIGH_CLASS_CARDINALITY_THRESHOLD:
            return (
                "classification",
                f"Categorical column with {unique_count} classes suggests multiclass "
                "classification, though high class cardinality should be reviewed.",
            )
        return (
            "classification",
            f"Categorical column with {unique_count} distinct values suggests classification.",
        )
    if detected_type == "numerical":
        finite, _, _ = extract_finite_numeric(series)
        if (
            finite.size >= 10
            and _is_integer_like(finite)
            and 2 <= unique_count <= 10
            and (unique_count / finite.size) <= 0.2
        ):
            return (
                "classification",
                f"Low-cardinality integer column ({unique_count} distinct values) may represent "
                "discrete classes; confirm whether classification or regression matches your domain.",
            )
        return (
            "regression",
            "Continuous or multi-valued numerical column suggests regression.",
        )
    return (
        "review_needed",
        f"Column inferred as '{detected_type}'; confirm whether it is an appropriate target.",
    )


def _build_classification_summary(
    series: pd.Series,
    *,
    top_n: int,
) -> dict[str, Any]:
    total_rows = int(len(series))
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    valid_count = int(len(non_null))

    if valid_count == 0:
        return {
            "num_classes": 0,
            "valid_count": 0,
            "missing_count": missing_count,
            "missing_percentage": round((missing_count / total_rows) * 100.0, 2)
            if total_rows > 0
            else 0.0,
            "class_distribution": [],
            "majority_class": None,
            "minority_class": None,
            "imbalance_ratio": None,
            "imbalance_level": "undefined",
        }

    counts = non_null.astype(str).value_counts()
    num_classes = int(len(counts))
    top_counts = counts.iloc[:top_n]
    distribution = [
        {
            "label": str(label),
            "count": int(cnt),
            "percentage": round((int(cnt) / valid_count) * 100.0, 2),
            "is_other": False,
        }
        for label, cnt in top_counts.items()
    ]
    if num_classes > top_n:
        other_classes = num_classes - top_n
        other_count = int(counts.iloc[top_n:].sum())
        distribution.append(
            {
                "label": f"Other ({other_classes} classes)",
                "count": other_count,
                "percentage": round((other_count / valid_count) * 100.0, 2),
                "is_other": True,
            }
        )

    maj_label = str(counts.index[0])
    maj_count = int(counts.iloc[0])
    min_label = str(counts.index[-1])
    min_count = int(counts.iloc[-1])

    imbalance_ratio = round(maj_count / min_count, 2) if min_count > 0 else None
    if num_classes < 2 or imbalance_ratio is None:
        imbalance_level = "undefined"
    elif imbalance_ratio >= SEVERE_IMBALANCE_RATIO:
        imbalance_level = "severe"
    elif imbalance_ratio >= MODERATE_IMBALANCE_RATIO:
        imbalance_level = "moderate"
    else:
        imbalance_level = "balanced"

    return {
        "num_classes": num_classes,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": round((missing_count / total_rows) * 100.0, 2)
        if total_rows > 0
        else 0.0,
        "class_distribution": distribution,
        "majority_class": {
            "label": maj_label,
            "count": maj_count,
            "percentage": round((maj_count / valid_count) * 100.0, 2),
        },
        "minority_class": {
            "label": min_label,
            "count": min_count,
            "percentage": round((min_count / valid_count) * 100.0, 2),
        },
        "imbalance_ratio": imbalance_ratio,
        "imbalance_level": imbalance_level,
    }


def _compute_regression_feature_relationships(
    df: pd.DataFrame,
    target_column: str,
) -> list[dict[str, Any]]:
    target_series = pd.to_numeric(get_column_series(df, target_column), errors="coerce")
    target_finite = target_series.where(np.isfinite(target_series))

    relationships: list[dict[str, Any]] = []
    for idx, raw_col in enumerate(df.columns):
        col_name = str(raw_col)
        if col_name == target_column:
            continue
        col_series = df.iloc[:, idx]
        col_type, _ = detect_detailed_column_type(col_series)
        if col_type != "numerical":
            continue

        feat_series = pd.to_numeric(col_series, errors="coerce")
        feat_finite = feat_series.where(np.isfinite(feat_series))
        paired = pd.DataFrame({"x": feat_finite, "y": target_finite}).dropna()
        valid_pairs = int(len(paired))
        if valid_pairs < 3 or paired["x"].nunique() < 2 or paired["y"].nunique() < 2:
            pearson_val = None
            spearman_val = None
        else:
            pearson_val = round_or_none(paired["x"].corr(paired["y"], method="pearson"))
            spearman_val = round_or_none(paired["x"].corr(paired["y"], method="spearman"))

        relationships.append(
            {
                "feature": col_name,
                "valid_pair_count": valid_pairs,
                "pearson": pearson_val,
                "spearman": spearman_val,
            }
        )

    relationships.sort(
        key=lambda item: (
            -(abs(item["pearson"]) if item["pearson"] is not None else -1.0),
            item["feature"],
        )
    )
    return relationships[:MAX_REGRESSION_FEATURE_RELATIONS]


def compute_target_exploration(
    df: pd.DataFrame,
    target_column: str,
    *,
    bins: int | None = None,
    top_n: int = DEFAULT_TOP_CATEGORIES,
) -> dict[str, Any]:
    """Explore a candidate ML target column (read-only, suggestion only)."""
    if top_n < MIN_TOP_CATEGORIES or top_n > MAX_TOP_CATEGORIES:
        raise EDAParameterError(
            f"top_n must be between {MIN_TOP_CATEGORIES} and {MAX_TOP_CATEGORIES}."
        )

    series = get_column_series(df, target_column)
    detected_type, has_mixed_types = detect_detailed_column_type(series)

    total_rows = int(len(df))
    missing_count = int(series.isna().sum())
    missing_pct = round((missing_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
    valid_count = total_rows - missing_count
    unique_count = int(series.dropna().nunique())

    suggested_task, rationale = _suggest_task_type(series, detected_type, valid_count, unique_count)

    warnings: list[dict[str, str]] = []
    if valid_count == 0:
        warnings.append(
            {
                "code": "entirely_missing",
                "severity": "high",
                "message": "Target column contains only missing values and cannot be modeled as-is.",
            }
        )
    elif unique_count <= 1:
        warnings.append(
            {
                "code": "constant_column",
                "severity": "high",
                "message": "Target column has only one unique value (zero variance).",
            }
        )

    if missing_count > 0 and valid_count > 0:
        warnings.append(
            {
                "code": "missing_target_values",
                "severity": "medium",
                "message": (
                    f"Target column has {missing_count:,} missing value(s) ({missing_pct}%). "
                    "Rows with missing targets generally cannot be used directly for supervised training."
                ),
            }
        )

    if has_mixed_types:
        warnings.append(
            {
                "code": "mixed_data_types",
                "severity": "medium",
                "message": "Target column contains mixed data types, which may require review.",
            }
        )

    if detected_type in ("datetime", "unknown"):
        warnings.append(
            {
                "code": "unsupported_target_type",
                "severity": "medium",
                "message": (
                    f"Target column is inferred as '{detected_type}', which is typically not "
                    "a standard classification or regression target without feature engineering."
                ),
            }
        )

    if (
        valid_count >= 10
        and detected_type in ("categorical", "text")
        and (unique_count / valid_count) >= NEARLY_UNIQUE_RATIO_THRESHOLD
    ):
        warnings.append(
            {
                "code": "nearly_unique_identifier",
                "severity": "high",
                "message": (
                    f"{unique_count:,} of {valid_count:,} values are unique; this column looks "
                    "like an identifier or free-text field rather than a predictive target."
                ),
            }
        )

    classification_view: dict[str, Any] | None = None
    regression_view: dict[str, Any] | None = None

    if suggested_task == "classification" or detected_type in ("categorical", "boolean", "text"):
        classification_view = _build_classification_summary(series, top_n=top_n)
        if classification_view["num_classes"] > HIGH_CLASS_CARDINALITY_THRESHOLD:
            warnings.append(
                {
                    "code": "high_class_cardinality",
                    "severity": "medium",
                    "message": (
                        f"Column has {classification_view['num_classes']:,} distinct classes "
                        f"(threshold: {HIGH_CLASS_CARDINALITY_THRESHOLD}); verify whether this is "
                        "an intended classification target."
                    ),
                }
            )
        if classification_view["imbalance_level"] == "severe":
            warnings.append(
                {
                    "code": "severe_class_imbalance",
                    "severity": "medium",
                    "message": (
                        f"Majority-to-minority class ratio is "
                        f"{classification_view['imbalance_ratio']}:1 (heuristic threshold: "
                        f"{SEVERE_IMBALANCE_RATIO}:1). Consider stratified validation and "
                        "class-aware metrics during modeling."
                    ),
                }
            )

    if suggested_task == "regression" or detected_type == "numerical":
        uni = compute_univariate_analysis(df, target_column, bins=bins)
        stats = uni["statistics"]
        regression_view = {
            "statistics": stats,
            "histogram": uni["histogram"],
            "box_plot": uni["box_plot"],
            "skewness": stats.get("skewness"),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "non_finite_count": uni.get("non_finite_count", 0),
            "feature_relationships": _compute_regression_feature_relationships(df, target_column),
        }

    return {
        "target_column": target_column,
        "dtype": str(series.dtype),
        "detected_type": detected_type,
        "has_mixed_types": has_mixed_types,
        "row_count": total_rows,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "missing_percentage": missing_pct,
        "unique_count": unique_count,
        "suggested_task_type": suggested_task,
        "suggestion_rationale": rationale,
        "suggestion_disclaimer": (
            "This task type is an exploratory heuristic suggestion, not an authoritative "
            "configuration. Confirm the target column and task type explicitly before modeling. "
            "Exploratory feature correlations do not guarantee predictive performance."
        ),
        "warnings": warnings,
        "classification": classification_view,
        "regression": regression_view,
    }
