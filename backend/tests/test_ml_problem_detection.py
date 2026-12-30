"""Tests for ML problem type recommendations and override eligibility."""

import pandas as pd

from app.ml_engine.experiments.problem_detection import recommend_problem_type


def test_problem_detection_binary_multiclass_regression_and_integer_override() -> None:
    df = pd.DataFrame(
        {
            "binary_num": [0, 1] * 10,
            "rating_int": [1, 2, 3, 4, 5] * 4,
            "price": [100.5 + i * 12.3 for i in range(20)],
            "species": ["cat", "dog", "bird", "cat", "dog"] * 4,
            "user_id": [f"u_{i}" for i in range(20)],
            "const": [7] * 20,
        }
    )

    bin_rec = recommend_problem_type(df, "binary_num")
    assert bin_rec["recommended_problem_type"] == "binary_classification"
    assert bin_rec["requires_user_confirmation"] is True
    assert "regression" in bin_rec["valid_override_types"]

    rating_rec = recommend_problem_type(df, "rating_int")
    assert rating_rec["recommended_problem_type"] == "multiclass_classification"
    assert "regression" in rating_rec["valid_override_types"]
    assert len(rating_rec["alternative_interpretations"]) >= 1

    reg_rec = recommend_problem_type(df, "price")
    assert reg_rec["recommended_problem_type"] == "regression"

    mc_rec = recommend_problem_type(df, "species")
    assert mc_rec["recommended_problem_type"] == "multiclass_classification"
    assert mc_rec["valid_override_types"] == ["multiclass_classification"]

    # Identifier and constant targets should recommend None with explicit warnings.
    id_rec = recommend_problem_type(df, "user_id")
    assert id_rec["recommended_problem_type"] is None
    assert len(id_rec["warnings"]) >= 1

    const_rec = recommend_problem_type(df, "const")
    assert const_rec["recommended_problem_type"] is None
    assert len(const_rec["unsupported_problem_types"]) == 5
