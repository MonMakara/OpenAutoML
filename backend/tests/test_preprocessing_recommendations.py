"""Tests for deterministic automatic preprocessing recommendations."""

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.config import PreprocessingConfig, validate_preprocessing_config
from app.ml_engine.preprocessing.recommendations import generate_preprocessing_recommendations


def test_recommendations_classify_safely_and_never_auto_enable_destructive_steps() -> None:
    df = pd.DataFrame(
        {
            "customer_id": [f"ID-{i}" for i in range(20)],
            "age": [20.0, 25.0, np.nan, 35.0, 40.0] * 4,
            "city": ["Austin", "Denver", None, "Austin", "Boston"] * 4,
            "signup": [f"2025-01-{i + 1:02d}" for i in range(20)],
            "const_col": ["same"] * 20,
            "churn": ["no", "yes", "no", "no", "yes"] * 4,
        }
    )
    # Add exact duplicate row.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    result = generate_preprocessing_recommendations(df, target_column="churn")
    recs_by_id = {r["id"]: r for r in result["recommendations"]}

    assert "rec_exclude_identifiers" in recs_by_id
    assert "rec_exclude_constants" in recs_by_id
    assert "rec_review_duplicates" in recs_by_id
    assert "rec_impute_numerical" in recs_by_id
    assert "rec_impute_categorical" in recs_by_id
    assert "rec_datetime_features" in recs_by_id
    assert "rec_one_hot_encode" in recs_by_id
    assert "rec_numerical_scaling" in recs_by_id

    # Destructive recommendations must NEVER be auto-enabled.
    for rec in result["recommendations"]:
        if rec["classification"] == "potentially_destructive":
            assert rec["auto_enabled"] is False
            assert rec["suggested_step"]["enabled"] is False

    # Suggested starter config must pass validation cleanly and protect target_column.
    starter_cfg = PreprocessingConfig.model_validate(result["suggested_config"])
    val = validate_preprocessing_config(starter_cfg, df)
    assert val["valid"] is True
    assert starter_cfg.target_column == "churn"
