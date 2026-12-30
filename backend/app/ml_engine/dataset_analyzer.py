"""Basic exploratory profiling for tabular datasets (read-only; no preprocessing).

Calculation semantics (all results are exact over the loaded bounded DataFrame):
- Missing percentage per column: `(missing_count / row_count) * 100`.
- Total missing percentage: `(total_missing_values / (row_count * column_count)) * 100`.
- Duplicate row percentage: `(duplicate_row_count / row_count) * 100`, counting exact
  subsequent duplicate rows (`pandas.DataFrame.duplicated()`).
- Unique percentage per column: `(unique_count / non_null_count) * 100` (excluding nulls).
- Numerical statistics (`min`, `max`, `mean`, `median`, `q1`, `q3`, `std`) are computed
  strictly over finite non-null values (`np.isfinite`). Sample standard deviation uses
  `ddof=1` and is `None` when fewer than 2 finite values exist.
- Column `detected_type` (`numerical`, `categorical`, `boolean`, `datetime`, `text`,
  `unknown`) is a heuristic inference and should be reviewed by the user.
- This module never mutates the input DataFrame and performs no imputation, outlier
  removal, scaling, or encoding.
"""

from datetime import date, datetime
from decimal import Decimal
import re
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.exceptions import EmptyDatasetError

_ISO_DATE_PATTERN = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_HIGH_CARDINALITY_MIN_UNIQUE = 50
_HIGH_CARDINALITY_MIN_ROWS = 20
_HIGH_CARDINALITY_RATIO = 0.8
_TEXT_MEAN_LENGTH_THRESHOLD = 40.0
_TEXT_MAX_LENGTH_THRESHOLD = 100

METHODOLOGY_NOTES: tuple[str, ...] = (
    "All counts and statistics are exact over the loaded dataset rows; no sampling or preprocessing is applied.",
    "Column types are inferred heuristically and should be confirmed before modeling.",
    "Missing percentage uses total rows as denominator; unique percentage uses non-null rows as denominator.",
    "Numerical statistics exclude missing and non-finite (+/-Infinity) values; sample std uses ddof=1 and is null when fewer than 2 finite values exist.",
)


def detect_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split DataFrame columns into broad numerical and categorical column lists.

    Boolean columns are treated as categorical rather than numerical so they
    are not averaged or scaled like continuous numbers.
    """
    numerical_columns: list[str] = []
    categorical_columns: list[str] = []

    for col_idx, column_name in enumerate(df.columns):
        series = df.iloc[:, col_idx]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numerical_columns.append(str(column_name))
        else:
            categorical_columns.append(str(column_name))

    return numerical_columns, categorical_columns


def _classify_scalar_family(value: Any) -> str:
    """Group a non-null Python/NumPy scalar into a coarse type family."""
    if isinstance(value, (bool, np.bool_)):
        return "boolean"
    if isinstance(value, (int, float, np.number, Decimal)):
        return "number"
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return "datetime"
    if isinstance(value, str):
        return "string"
    return "other"


def _looks_like_datetime_strings(values: list[str]) -> bool:
    """Infer whether a list of non-empty strings predominantly represents ISO-like dates."""
    stripped = [v.strip() for v in values if v.strip()]
    if not stripped:
        return False

    iso_matches = sum(1 for v in stripped if _ISO_DATE_PATTERN.match(v))
    if (iso_matches / len(stripped)) < 0.9:
        return False

    parsed = pd.to_datetime(pd.Series(stripped), format="mixed", errors="coerce")
    return float(parsed.notna().mean()) >= 0.9


def detect_detailed_column_type(series: pd.Series) -> tuple[str, bool]:
    """Infer a detailed semantic column type and whether mixed scalar types exist.

    Returns:
        Tuple of `(detected_type, has_mixed_types)` where `detected_type` is one of:
        `numerical`, `categorical`, `boolean`, `datetime`, `text`, or `unknown`.
    """
    if pd.api.types.is_bool_dtype(series):
        return "boolean", False
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime", False
    if pd.api.types.is_numeric_dtype(series):
        return "numerical", False

    non_null = series.dropna()
    if non_null.empty:
        return "unknown", False

    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical", False

    # Pure pandas string dtype (pandas 2.x/3.x StringDtype) contains only strings.
    if pd.api.types.is_string_dtype(series) and series.dtype != object:
        str_values = [str(v) for v in non_null.tolist()]
        if _looks_like_datetime_strings(str_values):
            return "datetime", False
        lengths = [len(v) for v in str_values]
        mean_len = sum(lengths) / len(lengths)
        max_len = max(lengths)
        unique_ratio = len(set(str_values)) / len(str_values)
        if mean_len >= _TEXT_MEAN_LENGTH_THRESHOLD or (
            max_len >= _TEXT_MAX_LENGTH_THRESHOLD and unique_ratio >= 0.5
        ):
            return "text", False
        return "categorical", False

    # Object dtype: inspect actual Python scalar families to catch mixed/unsupported types.
    values = non_null.tolist()
    families = {_classify_scalar_family(v) for v in values}

    if "other" in families:
        return "unknown", len(families) > 1
    if len(families) > 1:
        return "unknown", True

    sole_family = next(iter(families))
    if sole_family == "boolean":
        return "boolean", False
    if sole_family == "datetime":
        return "datetime", False
    if sole_family == "number":
        return "numerical", False

    str_values = [str(v) for v in values]
    if _looks_like_datetime_strings(str_values):
        return "datetime", False
    lengths = [len(v) for v in str_values]
    mean_len = sum(lengths) / len(lengths)
    max_len = max(lengths)
    unique_ratio = len(set(str_values)) / len(str_values)
    if mean_len >= _TEXT_MEAN_LENGTH_THRESHOLD or (
        max_len >= _TEXT_MAX_LENGTH_THRESHOLD and unique_ratio >= 0.5
    ):
        return "text", False
    return "categorical", False


def _safe_nunique(series: pd.Series) -> int:
    """Count distinct non-null values even if an object column contains unhashable items."""
    try:
        return int(series.nunique(dropna=True))
    except TypeError:
        return int(series.dropna().map(repr).nunique())


def _safe_duplicate_row_count(df: pd.DataFrame) -> int:
    """Count exact duplicate rows without mutating df, handling unhashable cells safely."""
    try:
        return int(df.duplicated().sum())
    except TypeError:
        safe_copy = df.copy()
        for col_idx in range(len(safe_copy.columns)):
            col_series = safe_copy.iloc[:, col_idx]
            if col_series.dtype == object:
                safe_copy.iloc[:, col_idx] = col_series.map(
                    lambda value: None if pd.isna(value) else repr(value)
                )
        return int(safe_copy.duplicated().sum())


def _summarize_column(
    series: pd.Series,
    column_name: str,
    inferred_type: str,
    total_rows: int,
) -> dict[str, Any]:
    """Build a strict JSON-ready profiling summary dictionary for a single column."""
    missing_count = int(series.isna().sum())
    non_null_count = total_rows - missing_count
    missing_percentage = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
    unique_count = _safe_nunique(series)
    unique_percentage = (
        round((unique_count / non_null_count) * 100, 2) if non_null_count > 0 else 0.0
    )

    detected_type, has_mixed_types = detect_detailed_column_type(series)
    is_all_missing = non_null_count == 0
    is_constant = non_null_count > 0 and unique_count == 1
    is_high_cardinality = (
        detected_type in {"categorical", "text", "unknown"}
        and non_null_count > 0
        and (
            unique_count > _HIGH_CARDINALITY_MIN_UNIQUE
            or (
                non_null_count >= _HIGH_CARDINALITY_MIN_ROWS
                and (unique_count / non_null_count) >= _HIGH_CARDINALITY_RATIO
            )
        )
    )

    summary: dict[str, Any] = {
        "name": column_name,
        "dtype": str(series.dtype),
        "inferred_type": inferred_type,
        "detected_type": detected_type,
        "missing_count": missing_count,
        "non_null_count": non_null_count,
        "missing_percentage": missing_percentage,
        "unique_count": unique_count,
        "unique_percentage": unique_percentage,
        "is_constant": is_constant,
        "is_all_missing": is_all_missing,
        "is_high_cardinality": is_high_cardinality,
        "has_mixed_types": has_mixed_types,
        "finite_count": None,
        "non_finite_count": 0,
        "min": None,
        "max": None,
        "mean": None,
        "median": None,
        "std": None,
        "q1": None,
        "q3": None,
    }

    if inferred_type == "numerical" or detected_type == "numerical":
        non_null = series.dropna()
        if not non_null.empty:
            numeric_values = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype=float)
            valid_numeric = numeric_values[~np.isnan(numeric_values)]
            finite_values = valid_numeric[np.isfinite(valid_numeric)]
            non_finite_count = int(valid_numeric.size - finite_values.size)
            summary["finite_count"] = int(finite_values.size)
            summary["non_finite_count"] = non_finite_count
            if finite_values.size > 0:
                summary["min"] = round(float(np.min(finite_values)), 4)
                summary["max"] = round(float(np.max(finite_values)), 4)
                summary["mean"] = round(float(np.mean(finite_values)), 4)
                summary["median"] = round(float(np.median(finite_values)), 4)
                summary["q1"] = round(float(np.percentile(finite_values, 25)), 4)
                summary["q3"] = round(float(np.percentile(finite_values, 75)), 4)
                if finite_values.size >= 2:
                    summary["std"] = round(float(np.std(finite_values, ddof=1)), 4)
        else:
            summary["finite_count"] = 0

    return summary


def analyze_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute basic dataset profiling statistics, column types, missingness, and duplicates.

    Does not mutate `df` and performs no preprocessing.
    """
    if df.empty or len(df.columns) == 0:
        raise EmptyDatasetError("Cannot analyze an empty dataset.")

    row_count = int(len(df))
    column_count = int(len(df.columns))
    total_cells = row_count * column_count
    duplicate_row_count = _safe_duplicate_row_count(df)
    duplicate_row_percentage = (
        round((duplicate_row_count / row_count) * 100, 2) if row_count > 0 else 0.0
    )
    total_missing_values = int(df.isna().sum().sum())
    total_missing_percentage = (
        round((total_missing_values / total_cells) * 100, 2) if total_cells > 0 else 0.0
    )

    numerical_columns, categorical_columns = detect_column_types(df)

    column_summaries: list[dict[str, Any]] = []
    column_type_counts: dict[str, int] = {
        "numerical": 0,
        "categorical": 0,
        "boolean": 0,
        "datetime": 0,
        "text": 0,
        "unknown": 0,
    }
    boolean_columns: list[str] = []
    datetime_columns: list[str] = []
    text_columns: list[str] = []
    unknown_columns: list[str] = []

    columns_with_missing: list[str] = []
    all_missing_columns: list[str] = []
    constant_columns: list[str] = []
    high_cardinality_columns: list[str] = []
    mixed_type_columns: list[str] = []
    non_finite_columns: list[str] = []

    for col_idx, raw_name in enumerate(df.columns):
        series = df.iloc[:, col_idx]
        col_name = str(raw_name)
        is_numerical = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        )
        col_summary = _summarize_column(
            series=series,
            column_name=col_name,
            inferred_type="numerical" if is_numerical else "categorical",
            total_rows=row_count,
        )
        column_summaries.append(col_summary)

        detected = col_summary["detected_type"]
        column_type_counts[detected] = column_type_counts.get(detected, 0) + 1
        if detected == "boolean":
            boolean_columns.append(col_name)
        elif detected == "datetime":
            datetime_columns.append(col_name)
        elif detected == "text":
            text_columns.append(col_name)
        elif detected == "unknown":
            unknown_columns.append(col_name)

        if col_summary["missing_count"] > 0:
            columns_with_missing.append(col_name)
        if col_summary["is_all_missing"]:
            all_missing_columns.append(col_name)
        if col_summary["is_constant"]:
            constant_columns.append(col_name)
        if col_summary["is_high_cardinality"]:
            high_cardinality_columns.append(col_name)
        if col_summary["has_mixed_types"]:
            mixed_type_columns.append(col_name)
        if col_summary["non_finite_count"] > 0:
            non_finite_columns.append(col_name)

    return {
        "row_count": row_count,
        "column_count": column_count,
        "total_cells": total_cells,
        "duplicate_row_count": duplicate_row_count,
        "duplicate_row_percentage": duplicate_row_percentage,
        "total_missing_values": total_missing_values,
        "total_missing_percentage": total_missing_percentage,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "boolean_columns": boolean_columns,
        "datetime_columns": datetime_columns,
        "text_columns": text_columns,
        "unknown_columns": unknown_columns,
        "column_type_counts": column_type_counts,
        "quality_indicators": {
            "columns_with_missing": columns_with_missing,
            "all_missing_columns": all_missing_columns,
            "constant_columns": constant_columns,
            "high_cardinality_columns": high_cardinality_columns,
            "mixed_type_columns": mixed_type_columns,
            "non_finite_columns": non_finite_columns,
        },
        "methodology_notes": list(METHODOLOGY_NOTES),
        "columns": column_summaries,
    }
