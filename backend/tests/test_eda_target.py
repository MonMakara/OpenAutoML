"""Unit tests for read-only EDA target variable exploration."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.eda.common import EDAColumnNotFoundError
from app.ml_engine.eda.target import compute_target_exploration


def test_target_exploration_imbalanced_classification() -> None:
    df = pd.DataFrame(
        {
            "churn": ["no"] * 18 + ["yes"] * 2 + [None],
            "age": list(range(20, 41)),
        }
    )
    snapshot = df.copy(deep=True)

    result = compute_target_exploration(df, "churn")
    assert result["suggested_task_type"] == "classification"
    assert result["missing_count"] == 1
    assert result["classification"] is not None
    assert result["classification"]["num_classes"] == 2
    assert result["classification"]["majority_class"]["label"] == "no"
    assert result["classification"]["minority_class"]["label"] == "yes"
    assert result["classification"]["imbalance_ratio"] == 9.0
    assert result["classification"]["imbalance_level"] == "severe"

    warning_codes = {w["code"] for w in result["warnings"]}
    assert "severe_class_imbalance" in warning_codes
    assert "missing_target_values" in warning_codes
    pd.testing.assert_frame_equal(df, snapshot)


def test_target_exploration_regression_with_feature_relationships() -> None:
    x = np.arange(1, 21, dtype=float)
    df = pd.DataFrame(
        {
            "price": x * 10.0 + 5.0,
            "sqft": x * 100.0,
            "noise": [1.0, 2.0, 1.0, 2.0] * 5,
            "city": ["A", "B"] * 10,
        }
    )

    result = compute_target_exploration(df, "price")
    assert result["suggested_task_type"] == "regression"
    assert result["regression"] is not None
    assert result["regression"]["histogram"]["bin_count"] > 0
    assert result["regression"]["box_plot"] is not None
    rels = result["regression"]["feature_relationships"]
    assert rels[0]["feature"] == "sqft"
    assert rels[0]["pearson"] == 1.0
    assert rels[0]["spearman"] == 1.0


def test_target_exploration_warns_on_constant_missing_and_identifier() -> None:
    df = pd.DataFrame(
        {
            "const": [7] * 12,
            "all_null": [None] * 12,
            "user_id": [f"usr_{i}" for i in range(12)],
        }
    )

    const_res = compute_target_exploration(df, "const")
    assert const_res["suggested_task_type"] == "review_needed"
    assert "constant_column" in {w["code"] for w in const_res["warnings"]}

    null_res = compute_target_exploration(df, "all_null")
    assert null_res["suggested_task_type"] == "review_needed"
    assert "entirely_missing" in {w["code"] for w in null_res["warnings"]}

    id_res = compute_target_exploration(df, "user_id")
    assert id_res["suggested_task_type"] == "review_needed"
    assert "nearly_unique_identifier" in {w["code"] for w in id_res["warnings"]}

    with pytest.raises(EDAColumnNotFoundError):
        compute_target_exploration(df, "nonexistent")
