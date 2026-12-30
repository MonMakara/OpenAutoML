"""Tests for experiment input feature selection validation and leakage warnings."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.feature_validation import validate_feature_selection


def test_feature_selection_warns_on_leakage_ids_constants_and_protects_target() -> None:
    df = pd.DataFrame(
        {
            "user_id": [f"usr_{i}" for i in range(15)],
            "age": [20 + i for i in range(15)],
            "const_col": [1] * 15,
            "all_null": [np.nan] * 15,
            "target_copy": ["no", "yes", "no"] * 5,
            "group_id": ["g1", "g2", "g3"] * 5,
            "churn": ["no", "yes", "no"] * 5,
        }
    )

    # Selecting target as feature must fail.
    bad = validate_feature_selection(df, target_column="churn", selected_features=["age", "churn"])
    assert bad["valid"] is False
    assert any(e["code"] == "TARGET_IN_FEATURES" for e in bad["errors"])

    # Default selection automatically excludes target and group_id (when not explicitly included).
    res = validate_feature_selection(df, target_column="churn", group_column="group_id")
    assert res["valid"] is True
    assert "churn" not in res["effective_features"]
    assert "group_id" not in res["effective_features"]

    warn_codes = {w["code"] for w in res["warnings"]}
    assert "IDENTIFIER_LIKE_FEATURE" in warn_codes
    assert "CONSTANT_FEATURE" in warn_codes
    assert "ALL_MISSING_FEATURE" in warn_codes
    assert "POTENTIAL_TARGET_LEAKAGE" in warn_codes

    # Excluding all features must fail.
    none_left = validate_feature_selection(
        df,
        target_column="churn",
        excluded_features=["user_id", "age", "const_col", "all_null", "target_copy", "group_id"],
    )
    assert none_left["valid"] is False
    assert any(e["code"] == "NO_USABLE_FEATURES" for e in none_left["errors"])
