"""Basic exploratory analysis for tabular datasets."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.exceptions import EmptyDatasetError


def detect_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split DataFrame columns into numerical and categorical column lists.

    Boolean columns are treated as categorical rather than numerical so they
    are not averaged or scaled like continuous numbers.

    Args:
        df: Loaded pandas DataFrame.

    Returns:
        Tuple of (numerical_columns, categorical_columns).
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


def _summarize_column(
    series: pd.Series,
    column_name: str,
    inferred_type: str,
    total_rows: int,
) -> dict[str, Any]:
    """Build a strict JSON-ready summary dictionary for a single column."""
    missing_count = int(series.isna().sum())
    missing_percentage = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
    unique_count = int(series.nunique(dropna=True))

    summary: dict[str, Any] = {
        "name": column_name,
        "dtype": str(series.dtype),
        "inferred_type": inferred_type,
        "missing_count": missing_count,
        "missing_percentage": missing_percentage,
        "unique_count": unique_count,
        "min": None,
        "max": None,
        "mean": None,
        "median": None,
    }

    if inferred_type == "numerical":
        non_null = series.dropna()
        if not non_null.empty:
            numeric_values = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype=float)
            finite_values = numeric_values[np.isfinite(numeric_values)]
            if finite_values.size > 0:
                summary["min"] = round(float(np.min(finite_values)), 4)
                summary["max"] = round(float(np.max(finite_values)), 4)
                summary["mean"] = round(float(np.mean(finite_values)), 4)
                summary["median"] = round(float(np.median(finite_values)), 4)

    return summary


def analyze_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute basic dataset statistics, column types, missing values, and duplicates.

    Args:
        df: Loaded pandas DataFrame.

    Returns:
        Dictionary matching the DatasetAnalysis schema.

    Raises:
        EmptyDatasetError: If the DataFrame has no rows or no columns.
    """
    if df.empty or len(df.columns) == 0:
        raise EmptyDatasetError("Cannot analyze an empty dataset.")

    row_count = int(len(df))
    column_count = int(len(df.columns))
    duplicate_row_count = int(df.duplicated().sum())
    total_missing_values = int(df.isna().sum().sum())

    numerical_columns, categorical_columns = detect_column_types(df)

    column_summaries: list[dict[str, Any]] = []
    for col_idx, raw_name in enumerate(df.columns):
        series = df.iloc[:, col_idx]
        is_numerical = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        )
        column_summaries.append(
            _summarize_column(
                series=series,
                column_name=str(raw_name),
                inferred_type="numerical" if is_numerical else "categorical",
                total_rows=row_count,
            )
        )

    return {
        "row_count": row_count,
        "column_count": column_count,
        "duplicate_row_count": duplicate_row_count,
        "total_missing_values": total_missing_values,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "columns": column_summaries,
    }
