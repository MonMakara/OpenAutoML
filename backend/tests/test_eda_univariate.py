"""Unit tests for univariate exploratory analysis across all column types."""

import json

import pandas as pd
import pytest

from app.ml_engine.eda.common import EDAColumnNotFoundError, EDAParameterError
from app.ml_engine.eda.univariate import compute_univariate_analysis


def test_numerical_univariate_histogram_boxplot_and_constant_handling():
    df = pd.DataFrame(
        {
            "score": [10.0, 12.0, 14.0, 15.0, 16.0, 18.0, 100.0, None],
            "const": [5.0] * 8,
        }
    )

    res = compute_univariate_analysis(df, "score", bins=4)
    assert json.dumps(res, allow_nan=False)
    assert res["detected_type"] == "numerical"
    assert res["compatible_charts"] == ["histogram", "box_plot"]
    assert res["missing_count"] == 1
    assert res["histogram"]["bin_count"] == 4
    assert sum(b["count"] for b in res["histogram"]["bins"]) == 7
    assert res["box_plot"]["outlier_count"] == 1
    assert res["box_plot"]["outlier_sample"] == [100.0]

    const_res = compute_univariate_analysis(df, "const", bins=10)
    assert const_res["histogram"]["bin_count"] == 1
    assert const_res["histogram"]["bins"][0]["count"] == 8

    with pytest.raises(EDAParameterError):
        compute_univariate_analysis(df, "score", bins=101)


def test_categorical_univariate_groups_high_cardinality_and_separates_missing():
    df = pd.DataFrame(
        {
            "cat": ["A", "A", "A", "B", "B", "C", "D", "E", None],
        }
    )

    res = compute_univariate_analysis(df, "cat", top_n=2)
    assert json.dumps(res, allow_nan=False)
    assert res["detected_type"] == "categorical"
    assert res["missing_count"] == 1
    assert res["cardinality"] == {
        "unique_count": 5,
        "displayed_categories": 2,
        "grouped_other_categories": 3,
    }
    assert len(res["bar_chart"]) == 3
    assert res["bar_chart"][2]["is_other"] is True
    assert res["bar_chart"][2]["count"] == 3
    # Missing values are never folded into valid categories
    assert sum(b["count"] for b in res["bar_chart"]) == 8


def test_boolean_datetime_and_missing_column_error():
    df = pd.DataFrame(
        {
            "flag": [True, False, True, None],
            "created": ["2026-01-01", "2026-01-01", "2026-02-01", None],
        }
    )

    bl = compute_univariate_analysis(df, "flag")
    assert bl["detected_type"] == "boolean"
    assert bl["missing_count"] == 1
    assert bl["bar_chart"][0] == {
        "label": "True",
        "count": 2,
        "percentage": 66.67,
        "is_other": False,
    }

    dt = compute_univariate_analysis(df, "created", time_interval="month")
    assert dt["detected_type"] == "datetime"
    assert dt["time_series"]["interval"] == "month"
    assert dt["time_series"]["points"] == [
        {"period": "2026-01", "count": 2},
        {"period": "2026-02", "count": 1},
    ]

    with pytest.raises(EDAColumnNotFoundError):
        compute_univariate_analysis(df, "missing_col")
