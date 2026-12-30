"""Unit tests for basic dataset analysis and column type detection."""

import json

import pandas as pd
import pytest

from app.ml_engine.dataset_analyzer import analyze_dataset, detect_column_types
from app.ml_engine.exceptions import EmptyDatasetError
from app.schemas.dataset import DatasetAnalysis


def test_detect_column_types_separates_numerical_and_categorical():
    df = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "income": [1000.5, 2000.0, 3000.25],
            "city": ["Paris", "Berlin", "Rome"],
            "is_active": [True, False, True],
        }
    )

    numerical, categorical = detect_column_types(df)

    assert numerical == ["age", "income"]
    assert categorical == ["city", "is_active"]


def test_analyze_dataset_counts_missing_values_duplicates_and_stats():
    df = pd.DataFrame(
        {
            "age": [20.0, 30.0, 30.0, None],
            "city": ["Paris", "Berlin", "Berlin", "Rome"],
        }
    )

    result = analyze_dataset(df)
    validated = DatasetAnalysis(**result)

    assert validated.row_count == 4
    assert validated.column_count == 2
    assert validated.duplicate_row_count == 1
    assert validated.total_missing_values == 1
    assert validated.numerical_columns == ["age"]
    assert validated.categorical_columns == ["city"]

    age_summary = next(col for col in validated.columns if col.name == "age")
    assert age_summary.inferred_type == "numerical"
    assert age_summary.missing_count == 1
    assert age_summary.missing_percentage == 25.0
    assert age_summary.unique_count == 2
    assert age_summary.min == 20.0
    assert age_summary.max == 30.0
    assert age_summary.mean == pytest.approx(26.6667, rel=1e-4)
    assert age_summary.median == 30.0

    city_summary = next(col for col in validated.columns if col.name == "city")
    assert city_summary.inferred_type == "categorical"
    assert city_summary.missing_count == 0
    assert city_summary.unique_count == 3
    assert city_summary.min is None
    assert city_summary.mean is None

    # Confirm the raw dict is directly JSON-serializable for API responses.
    assert json.dumps(result)


def test_analyze_dataset_handles_all_null_numerical_column():
    df = pd.DataFrame(
        {
            "measurement": pd.Series([None, None], dtype="float64"),
            "group": ["a", "b"],
        }
    )

    result = analyze_dataset(df)
    measurement = next(col for col in result["columns"] if col["name"] == "measurement")

    assert measurement["inferred_type"] == "numerical"
    assert measurement["missing_count"] == 2
    assert measurement["missing_percentage"] == 100.0
    assert measurement["min"] is None
    assert measurement["max"] is None
    assert measurement["mean"] is None
    assert measurement["median"] is None


def test_analyze_dataset_raises_on_empty_dataframe():
    empty_df = pd.DataFrame()

    with pytest.raises(EmptyDatasetError):
        analyze_dataset(empty_df)


def test_analyze_dataset_profiles_detailed_types_quartiles_std_and_quality_indicators():
    df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0, 40.0, float("inf")],
            "category": ["A", "B", "A", "C", "B"],
            "is_vip": [True, False, True, False, True],
            "signup_date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
                "2026-01-05",
            ],
            "review_text": [
                "This is a detailed customer review sentence explaining product quality.",
                "Another long narrative text describing shipping experience and support.",
                "Comprehensive feedback noting durability across multiple weeks of usage.",
                "Extended commentary mentioning packaging clarity and straightforward setup.",
                "Detailed paragraph reviewing value for money and overall satisfaction.",
            ],
            "constant_col": ["same", "same", "same", "same", "same"],
            "mixed_col": pd.Series([1, "two", 3.5, "four", 5], dtype=object),
            "empty_obj": pd.Series([None, None, None, None, None], dtype=object),
        }
    )
    snapshot = df.copy(deep=True)

    result = analyze_dataset(df)
    validated = DatasetAnalysis(**result)

    # Input DataFrame must never be mutated.
    pd.testing.assert_frame_equal(df, snapshot)
    assert json.dumps(result, allow_nan=False)

    assert validated.row_count == 5
    assert validated.column_count == 8
    assert validated.total_cells == 40
    assert validated.duplicate_row_count == 0
    assert validated.duplicate_row_percentage == 0.0
    assert validated.boolean_columns == ["is_vip"]
    assert validated.datetime_columns == ["signup_date"]
    assert validated.text_columns == ["review_text"]
    assert "mixed_col" in validated.unknown_columns
    assert "empty_obj" in validated.unknown_columns

    by_name = {col.name: col for col in validated.columns}

    amount = by_name["amount"]
    assert amount.detected_type == "numerical"
    assert amount.finite_count == 4
    assert amount.non_finite_count == 1
    assert amount.min == 10.0
    assert amount.max == 40.0
    assert amount.mean == 25.0
    assert amount.median == 25.0
    assert amount.q1 == 17.5
    assert amount.q3 == 32.5
    assert amount.std == pytest.approx(12.9099, rel=1e-4)

    assert by_name["constant_col"].is_constant is True
    assert by_name["empty_obj"].is_all_missing is True
    assert by_name["mixed_col"].has_mixed_types is True

    indicators = validated.quality_indicators
    assert "constant_col" in indicators.constant_columns
    assert "empty_obj" in indicators.all_missing_columns
    assert "mixed_col" in indicators.mixed_type_columns
    assert "amount" in indicators.non_finite_columns
    assert len(validated.methodology_notes) >= 3


def test_analyze_dataset_handles_single_row_high_cardinality_and_unhashable_objects():
    single_row = pd.DataFrame({"x": [42.0], "label": ["only"]})
    single_result = DatasetAnalysis(**analyze_dataset(single_row))
    x_col = next(c for c in single_result.columns if c.name == "x")
    assert x_col.mean == 42.0
    assert x_col.std is None  # ddof=1 requires >= 2 finite values

    # High-cardinality categorical column + unhashable dict values
    rows = 25
    hc_df = pd.DataFrame(
        {
            "order_code": [f"ORD-{i:04d}" for i in range(rows)],
            "nested": pd.Series([{"k": i % 3} for i in range(rows)], dtype=object),
        }
    )
    hc_result = DatasetAnalysis(**analyze_dataset(hc_df))
    assert json.dumps(hc_result.model_dump(mode="json"), allow_nan=False)
    by_name = {c.name: c for c in hc_result.columns}
    assert by_name["order_code"].is_high_cardinality is True
    assert "order_code" in hc_result.quality_indicators.high_cardinality_columns
    assert by_name["nested"].detected_type == "unknown"
    assert by_name["nested"].unique_count == 3
