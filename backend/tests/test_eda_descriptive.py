"""Unit tests for extended descriptive statistics against independently verified values."""

import json
import statistics

import pandas as pd
import pytest

from app.ml_engine.eda.common import EDAParameterError
from app.ml_engine.eda.descriptive import (
    compute_column_descriptive,
    compute_numerical_descriptive,
)


def test_numerical_descriptive_matches_independent_statistics_calculations():
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    df = pd.DataFrame({"x": values + [None, float("inf")]})
    snapshot = df.copy(deep=True)

    result = compute_column_descriptive(df, "x", percentiles=[10, 25, 50, 75, 90])
    stats = result["statistics"]

    # Confirm no mutation and strict JSON compliance
    pd.testing.assert_frame_equal(df, snapshot)
    assert json.dumps(result, allow_nan=False)

    assert result["detected_type"] == "numerical"
    assert stats["total_rows"] == 10
    assert stats["missing_count"] == 1
    assert stats["non_finite_count"] == 1
    assert stats["finite_count"] == 8
    assert stats["min"] == 2.0
    assert stats["max"] == 9.0
    assert stats["range"] == 7.0
    assert stats["mean"] == round(statistics.mean(values), 4)
    assert stats["median"] == round(statistics.median(values), 4)
    assert stats["mode"] == 4.0
    assert stats["mode_count"] == 3
    assert stats["variance"] == round(statistics.variance(values), 4)
    assert stats["std"] == round(statistics.stdev(values), 4)
    assert stats["q1"] == 4.0
    assert stats["q3"] == 5.5
    assert stats["iqr"] == 1.5
    assert stats["skewness"] is not None
    assert stats["excess_kurtosis"] is not None
    assert set(stats["percentiles"].keys()) == {"p10", "p25", "p50", "p75", "p90"}


def test_numerical_edge_cases_constant_single_row_and_all_missing():
    const_res = compute_numerical_descriptive(pd.Series([7.0, 7.0, 7.0, 7.0]))
    assert const_res["variance"] == 0.0
    assert const_res["std"] == 0.0
    assert const_res["skewness"] is None
    assert "zero variance" in const_res["undefined_reasons"]["skewness"].lower()
    assert const_res["excess_kurtosis"] is None

    single_res = compute_numerical_descriptive(pd.Series([42.0]))
    assert single_res["mean"] == 42.0
    assert single_res["variance"] is None
    assert single_res["std"] is None
    assert "variance" in single_res["undefined_reasons"]

    empty_res = compute_numerical_descriptive(pd.Series([None, float("nan")], dtype="float64"))
    assert empty_res["finite_count"] == 0
    assert empty_res["mean"] is None
    assert json.dumps(empty_res, allow_nan=False)

    with pytest.raises(EDAParameterError):
        compute_numerical_descriptive(pd.Series([1.0, 2.0]), percentiles=[150.0])


def test_categorical_datetime_boolean_and_mixed_descriptive_statistics():
    df = pd.DataFrame(
        {
            "city": ["Paris", "Paris", "Rome", None],
            "event_date": ["2026-01-01", "2026-01-02", "2026-01-11", None],
            "flag": [True, True, False, None],
            "mixed": pd.Series([1, "two", 3, None], dtype=object),
        }
    )

    cat = compute_column_descriptive(df, "city")
    assert cat["detected_type"] == "categorical"
    assert cat["statistics"]["valid_count"] == 3
    assert cat["statistics"]["missing_count"] == 1
    assert cat["statistics"]["unique_count"] == 2
    assert cat["statistics"]["most_frequent_value"] == "Paris"
    assert cat["statistics"]["most_frequent_percentage"] == 66.67

    dt = compute_column_descriptive(df, "event_date", time_interval="day")
    assert dt["detected_type"] == "datetime"
    assert dt["statistics"]["earliest"].startswith("2026-01-01")
    assert dt["statistics"]["latest"].startswith("2026-01-11")
    assert dt["statistics"]["date_range_days"] == 10.0
    assert dt["statistics"]["missing_count"] == 1
    assert len(dt["statistics"]["interval_counts"]) == 3

    bl = compute_column_descriptive(df, "flag")
    assert bl["detected_type"] == "boolean"
    assert bl["statistics"]["true_count"] == 2
    assert bl["statistics"]["false_count"] == 1
    assert bl["statistics"]["missing_count"] == 1
    assert bl["statistics"]["true_percentage"] == 66.67

    mx = compute_column_descriptive(df, "mixed")
    assert mx["detected_type"] == "unknown"
    assert mx["has_mixed_types"] is True
    assert json.dumps({"cat": cat, "dt": dt, "bl": bl, "mx": mx}, allow_nan=False)
