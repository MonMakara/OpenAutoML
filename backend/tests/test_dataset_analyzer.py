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
