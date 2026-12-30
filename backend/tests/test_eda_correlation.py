"""Statistical correctness tests for Pearson and Spearman correlation analysis."""

import json

import pandas as pd
import pytest

from app.ml_engine.eda.common import EDACompatibilityError, EDAParameterError
from app.ml_engine.eda.correlation import compute_correlation_analysis


def test_pearson_and_spearman_correlation_correctness_and_constant_handling():
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],  # exact +1.0 linear
            "c": [10.0, 8.0, 6.0, 4.0, 2.0],  # exact -1.0 linear
            "mono": [1.0, 4.0, 27.0, 256.0, 3125.0],  # monotonic nonlinear
            "const": [5.0, 5.0, 5.0, 5.0, 5.0],
            "sparse": [1.0, None, None, None, None],  # < 2 observations
            "cat": ["x", "y", "x", "y", "x"],
        }
    )

    pearson = compute_correlation_analysis(df, method="pearson", threshold=0.8)
    assert json.dumps(pearson, allow_nan=False)
    assert "cat" not in pearson["columns"]
    assert pearson["matrix"]["a"]["b"] == 1.0
    assert pearson["matrix"]["a"]["c"] == -1.0
    assert pearson["matrix"]["a"]["const"] is None
    assert pearson["matrix"]["a"]["sparse"] is None
    assert pearson["pairwise_counts"]["a"]["sparse"] == 1
    assert any(
        p["column_a"] == "a" and p["column_b"] == "const" for p in pearson["undefined_pairs"]
    )
    assert any(
        p["column_a"] == "a" and p["column_b"] == "b" and p["direction"] == "positive"
        for p in pearson["high_correlations"]
    )

    spearman = compute_correlation_analysis(df, method="spearman", threshold=0.8)
    assert spearman["matrix"]["a"]["mono"] == 1.0
    assert pearson["matrix"]["a"]["mono"] < 1.0


def test_correlation_validation_limits_and_non_numeric_rejection():
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "label": ["a", "b"]})

    with pytest.raises(EDAParameterError):
        compute_correlation_analysis(df, method="kendall")

    with pytest.raises(EDACompatibilityError):
        compute_correlation_analysis(df, columns=["x", "label"])

    wide_df = pd.DataFrame({f"c{i}": [1.0, 2.0, 3.0] for i in range(6)})
    with pytest.raises(EDAParameterError):
        compute_correlation_analysis(wide_df, columns=[f"c{i}" for i in range(5)], max_columns=4)
