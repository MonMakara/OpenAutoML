"""Read-only missing value exploration for Exploratory Data Analysis."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    DEFAULT_MISSING_MATRIX_ROWS,
    MAX_MISSING_MATRIX_COLUMNS,
    MAX_MISSING_MATRIX_ROWS,
    EDAParameterError,
    deterministic_sample_df,
    round_or_none,
)

DEFAULT_MAX_PATTERNS = 20
MAX_PATTERNS = 50
MAX_MISSING_CORRELATION_COLUMNS = 25


def _count_empty_strings(series: pd.Series) -> int:
    """Count non-null string cells that are empty or whitespace-only."""
    if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
        return 0
    non_null = series.dropna()
    if non_null.empty:
        return 0
    return int(sum(1 for val in non_null if isinstance(val, str) and val.strip() == ""))


def _count_non_finite_numeric(series: pd.Series) -> int:
    """Count non-null numeric values that are positive or negative infinity."""
    if pd.api.types.is_bool_dtype(series):
        return 0
    if not pd.api.types.is_numeric_dtype(series):
        return 0
    non_null = series.dropna()
    if non_null.empty:
        return 0
    arr = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype=float)
    valid = arr[~np.isnan(arr)]
    return int(np.sum(~np.isfinite(valid)))


def compute_missing_value_analysis(
    df: pd.DataFrame,
    *,
    max_matrix_rows: int = DEFAULT_MISSING_MATRIX_ROWS,
    max_matrix_columns: int = MAX_MISSING_MATRIX_COLUMNS,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
) -> dict[str, Any]:
    """Compute detailed read-only missing-value statistics, patterns, and matrix data."""
    if max_matrix_rows < 1 or max_matrix_rows > MAX_MISSING_MATRIX_ROWS:
        raise EDAParameterError(f"max_matrix_rows must be between 1 and {MAX_MISSING_MATRIX_ROWS}.")
    if max_matrix_columns < 1 or max_matrix_columns > MAX_MISSING_MATRIX_COLUMNS:
        raise EDAParameterError(
            f"max_matrix_columns must be between 1 and {MAX_MISSING_MATRIX_COLUMNS}."
        )
    if max_patterns < 1 or max_patterns > MAX_PATTERNS:
        raise EDAParameterError(f"max_patterns must be between 1 and {MAX_PATTERNS}.")

    row_count = int(len(df))
    column_count = int(len(df.columns))
    total_cells = row_count * column_count

    null_mask = df.isna()
    column_entries: list[dict[str, Any]] = []
    total_missing_cells = 0
    total_empty_strings = 0
    total_non_finite = 0

    for idx, raw_name in enumerate(df.columns):
        col_name = str(raw_name)
        series = df.iloc[:, idx]
        inferred_type, _ = detect_detailed_column_type(series)
        null_count = int(null_mask.iloc[:, idx].sum())
        valid_count = row_count - null_count
        empty_str_count = _count_empty_strings(series)
        non_finite_count = _count_non_finite_numeric(series)

        total_missing_cells += null_count
        total_empty_strings += empty_str_count
        total_non_finite += non_finite_count

        missing_pct = (null_count / row_count * 100.0) if row_count > 0 else 0.0
        completeness_pct = 100.0 - missing_pct if row_count > 0 else 0.0

        column_entries.append(
            {
                "name": col_name,
                "inferred_type": inferred_type,
                "missing_count": null_count,
                "valid_count": valid_count,
                "missing_percentage": round(missing_pct, 2),
                "completeness_percentage": round(completeness_pct, 2),
                "empty_string_count": empty_str_count,
                "non_finite_count": non_finite_count,
            }
        )

    # Sort columns by missing percentage descending, then name for deterministic display.
    column_entries_sorted = sorted(
        column_entries,
        key=lambda item: (-item["missing_percentage"], item["name"]),
    )

    if row_count > 0 and column_count > 0:
        row_has_missing = null_mask.any(axis=1)
        rows_with_missing = int(row_has_missing.sum())
    else:
        rows_with_missing = 0
    rows_without_missing = row_count - rows_with_missing
    complete_rows_pct = (rows_without_missing / row_count * 100.0) if row_count > 0 else 0.0
    total_missing_pct = (total_missing_cells / total_cells * 100.0) if total_cells > 0 else 0.0
    overall_completeness_pct = 100.0 - total_missing_pct if total_cells > 0 else 0.0

    # Common missing-value co-occurrence patterns (only rows with >=1 missing cell).
    patterns: list[dict[str, Any]] = []
    if row_count > 0 and column_count > 0 and rows_with_missing > 0:
        col_names = [str(c) for c in df.columns]
        missing_rows_mask = null_mask.loc[null_mask.any(axis=1)]
        pattern_counts: dict[tuple[str, ...], int] = {}
        for row_bools in missing_rows_mask.to_numpy(dtype=bool):
            key = tuple(col_names[i] for i, is_na in enumerate(row_bools) if is_na)
            pattern_counts[key] = pattern_counts.get(key, 0) + 1

        sorted_patterns = sorted(
            pattern_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:max_patterns]
        for cols_tuple, count in sorted_patterns:
            patterns.append(
                {
                    "missing_columns": list(cols_tuple),
                    "column_count": len(cols_tuple),
                    "row_count": int(count),
                    "percentage_of_rows": round(count / row_count * 100.0, 2),
                }
            )

    # Pairwise missingness indicator relationships for columns with partial missingness.
    partial_missing_cols = [
        entry["name"] for entry in column_entries_sorted if 0 < entry["missing_count"] < row_count
    ][:MAX_MISSING_CORRELATION_COLUMNS]

    missingness_relationships: list[dict[str, Any]] = []
    if len(partial_missing_cols) >= 2 and row_count >= 2:
        indicator_df = pd.DataFrame(
            {
                col: null_mask.iloc[:, list(map(str, df.columns)).index(col)].astype(float)
                for col in partial_missing_cols
            }
        )
        corr_df = indicator_df.corr(method="pearson")
        for i, col_a in enumerate(partial_missing_cols):
            for col_b in partial_missing_cols[i + 1 :]:
                val = round_or_none(corr_df.loc[col_a, col_b])
                if val is not None:
                    missingness_relationships.append(
                        {
                            "column_a": col_a,
                            "column_b": col_b,
                            "missingness_correlation": val,
                        }
                    )
        missingness_relationships.sort(
            key=lambda item: (-abs(item["missingness_correlation"]), item["column_a"])
        )

    # Sampled missingness matrix prioritizing columns with the highest missing rates.
    selected_matrix_cols = [entry["name"] for entry in column_entries_sorted[:max_matrix_columns]]
    columns_truncated = column_count > len(selected_matrix_cols)

    sampled_df, matrix_sampling = deterministic_sample_df(
        df,
        max_matrix_rows,
        reason="missingness matrix visualization payload cap",
    )
    matrix_rows: list[list[int]] = []
    row_indices: list[int] = []
    if selected_matrix_cols and len(sampled_df) > 0:
        str_cols = [str(c) for c in sampled_df.columns]
        col_positions = [str_cols.index(c) for c in selected_matrix_cols]
        sampled_null = sampled_df.iloc[:, col_positions].isna().to_numpy(dtype=int)
        matrix_rows = sampled_null.tolist()
        row_indices = [int(i) for i in sampled_df.index.tolist()]

    return {
        "summary": {
            "row_count": row_count,
            "column_count": column_count,
            "total_cells": total_cells,
            "total_missing_cells": total_missing_cells,
            "total_missing_percentage": round(total_missing_pct, 2),
            "overall_completeness_percentage": round(overall_completeness_pct, 2),
            "rows_with_missing": rows_with_missing,
            "rows_without_missing": rows_without_missing,
            "complete_rows_percentage": round(complete_rows_pct, 2),
            "columns_with_missing": sum(1 for c in column_entries if c["missing_count"] > 0),
            "total_empty_string_cells": total_empty_strings,
            "total_non_finite_cells": total_non_finite,
        },
        "columns": column_entries_sorted,
        "completeness_breakdown": [
            {
                "label": "Complete rows",
                "count": rows_without_missing,
                "percentage": round(complete_rows_pct, 2),
            },
            {
                "label": "Rows with missing values",
                "count": rows_with_missing,
                "percentage": round(100.0 - complete_rows_pct, 2) if row_count > 0 else 0.0,
            },
        ],
        "patterns": patterns,
        "missingness_relationships": missingness_relationships[:30],
        "missingness_matrix": {
            "columns": selected_matrix_cols,
            "columns_truncated": columns_truncated,
            "total_columns": column_count,
            "row_indices": row_indices,
            "matrix": matrix_rows,
            "sampling": matrix_sampling.to_dict(),
        },
        "conventions": (
            "Missing counts reflect values parsed as null (NaN/None/NaT) by the dataset loader. "
            "Non-null empty or whitespace-only strings and non-finite numeric values (+inf/-inf) "
            "are reported separately and are not silently redefined as missing. "
            "Original dataset values are never imputed or deleted."
        ),
    }
