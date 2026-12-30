"""Unit tests for the deterministic rule-based statistical insight engine."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.eda.common import EDAColumnNotFoundError, EDAParameterError
from app.ml_engine.eda.insights import compute_statistical_insights


def test_insights_detect_key_dataset_characteristics_deterministically() -> None:
    x = np.arange(1, 26, dtype=float)
    skewed = [1.0] * 20 + [2.0, 3.0, 10.0, 50.0, 500.0]
    df = pd.DataFrame(
        {
            "x": x,
            "y": x * 2.0 + 1.0,  # perfect correlation with x
            "skewed": skewed,  # right-skewed + IQR outliers
            "const": [42] * 25,  # zero variance
            "mostly_missing": [1.0] * 5 + [None] * 20,  # 80% missing
            "user_id": [f"id_{i}" for i in range(25)],  # high cardinality
            "target": ["no"] * 22 + ["yes"] * 3,  # severe imbalance
        }
    )
    # Add an exact duplicate row.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    snapshot = df.copy(deep=True)

    result = compute_statistical_insights(df, target_column="target")
    ids = {item["id"] for item in result["insights"]}

    assert "dataset_duplicate_rows" in ids
    assert "dataset_missing_values" in ids
    assert "col_high_missing_mostly_missing" in ids
    assert "col_constant_const" in ids
    assert "col_skewed_skewed" in ids
    assert "col_high_cardinality_user_id" in ids
    assert "pair_corr_x_y" in ids
    assert any(i.startswith("target_severe_class_imbalance") for i in ids)

    # Every insight must have a valid category, observation, measurements, and limitation.
    valid_categories = {"factual_observation", "heuristic_warning", "suggested_investigation"}
    for item in result["insights"]:
        assert item["category"] in valid_categories
        assert item["observation"]
        assert isinstance(item["measurements"], dict)
        assert item["limitation"]

    # Deterministic repeat run produces identical insight IDs.
    repeat = compute_statistical_insights(df, target_column="target")
    assert [i["id"] for i in repeat["insights"]] == [i["id"] for i in result["insights"]]
    pd.testing.assert_frame_equal(df, snapshot)


def test_insights_parameter_and_column_validation() -> None:
    df = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(EDAParameterError):
        compute_statistical_insights(df, correlation_threshold=1.5)
    with pytest.raises(EDAParameterError):
        compute_statistical_insights(df, skewness_threshold=0.1)
    with pytest.raises(EDAColumnNotFoundError):
        compute_statistical_insights(df, target_column="does_not_exist")
