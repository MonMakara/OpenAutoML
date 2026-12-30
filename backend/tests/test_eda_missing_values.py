"""Unit tests for read-only EDA missing value exploration."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.eda.common import EDAParameterError
from app.ml_engine.eda.missing_values import compute_missing_value_analysis


def test_missing_value_analysis_exact_counts_patterns_and_distinctions() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, None, None, 4.0, float("inf")],
            "b": ["x", None, "  ", "", "y"],
            "c": [10, 20, 30, 40, 50],
        }
    )
    original_snapshot = df.copy(deep=True)

    result = compute_missing_value_analysis(df)
    summary = result["summary"]

    assert summary["row_count"] == 5
    assert summary["column_count"] == 3
    assert summary["total_cells"] == 15
    assert summary["total_missing_cells"] == 3  # 2 in a, 1 in b
    assert summary["total_missing_percentage"] == 20.0
    assert summary["overall_completeness_percentage"] == 80.0
    assert summary["rows_with_missing"] == 2  # rows 1 and 2
    assert summary["rows_without_missing"] == 3
    assert summary["complete_rows_percentage"] == 60.0
    assert summary["columns_with_missing"] == 2
    assert summary["total_empty_string_cells"] == 2  # "  " and "" in b
    assert summary["total_non_finite_cells"] == 1  # +inf in a

    cols_by_name = {c["name"]: c for c in result["columns"]}
    assert cols_by_name["a"]["inferred_type"] == "numerical"
    assert cols_by_name["a"]["missing_count"] == 2
    assert cols_by_name["a"]["non_finite_count"] == 1
    assert cols_by_name["b"]["missing_count"] == 1
    assert cols_by_name["b"]["empty_string_count"] == 2
    assert cols_by_name["c"]["missing_count"] == 0
    assert cols_by_name["c"]["completeness_percentage"] == 100.0

    # Two missing patterns: ("a", "b") on row 1 and ("a",) on row 2.
    assert len(result["patterns"]) == 2
    pattern_sets = {tuple(p["missing_columns"]): p["row_count"] for p in result["patterns"]}
    assert pattern_sets == {("a", "b"): 1, ("a",): 1}

    # Missingness indicator relationship between a and b is positive.
    assert len(result["missingness_relationships"]) == 1
    assert result["missingness_relationships"][0]["missingness_correlation"] > 0

    # Verify original DataFrame is unchanged.
    pd.testing.assert_frame_equal(df, original_snapshot)


def test_missing_value_matrix_sampling_and_bounds() -> None:
    rng = np.random.default_rng(7)
    data = {f"col_{i}": rng.choice([1.0, np.nan], size=250) for i in range(4)}
    df = pd.DataFrame(data)

    result = compute_missing_value_analysis(df, max_matrix_rows=50, max_matrix_columns=3)
    matrix = result["missingness_matrix"]

    assert matrix["sampling"]["sampled"] is True
    assert matrix["sampling"]["original_count"] == 250
    assert matrix["sampling"]["analyzed_count"] == 50
    assert matrix["columns_truncated"] is True
    assert len(matrix["columns"]) == 3
    assert len(matrix["matrix"]) == 50
    assert len(matrix["row_indices"]) == 50

    with pytest.raises(EDAParameterError):
        compute_missing_value_analysis(df, max_matrix_rows=500)
    with pytest.raises(EDAParameterError):
        compute_missing_value_analysis(df, max_patterns=0)
