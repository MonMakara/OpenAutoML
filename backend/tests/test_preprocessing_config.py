"""Tests for declarative preprocessing configuration schemas and validation rules."""

import pandas as pd
from pydantic import ValidationError
import pytest

from app.ml_engine.preprocessing.config import (
    PreprocessingConfig,
    PreprocessingStepConfig,
    validate_preprocessing_config,
)


def test_valid_preprocessing_config_passes_and_serializes_cleanly() -> None:
    df = pd.DataFrame(
        {
            "age": [25.0, 30.0, None, 40.0],
            "city": ["Austin", "Denver", "Austin", None],
            "churn": ["no", "yes", "no", "no"],
        }
    )
    cfg = PreprocessingConfig(
        name="Baseline Prep",
        target_column="churn",
        steps=[
            PreprocessingStepConfig(
                id="s1",
                category="missing_values",
                operation="impute_median",
                columns=["age"],
            ),
            PreprocessingStepConfig(
                id="s2",
                category="encoding",
                operation="one_hot_encode",
                columns=["city"],
                params={"max_categories": 10},
            ),
            PreprocessingStepConfig(
                id="s3",
                category="scaling",
                operation="standard_scale",
                columns=["age"],
            ),
        ],
    )

    result = validate_preprocessing_config(cfg, df)
    assert result["valid"] is True
    assert result["errors"] == []
    assert result["effective_features"] == ["age", "city"]

    # Round-trip JSON serialization must preserve config identically.
    dumped = cfg.model_dump_json()
    reloaded = PreprocessingConfig.model_validate_json(dumped)
    assert reloaded == cfg


def test_rejects_unknown_operation_arbitrary_code_and_target_mutation() -> None:
    # Arbitrary / non-allowlisted operations rejected at schema level.
    with pytest.raises(ValidationError):
        PreprocessingStepConfig(
            id="bad",
            category="transformations",
            operation="exec('import os')",
            columns=["age"],
        )

    # Extra unknown fields forbidden.
    with pytest.raises(ValidationError):
        PreprocessingConfig(name="Bad", custom_code="os.system('ls')")

    df = pd.DataFrame({"age": [10.0, 20.0, 30.0], "city": ["A", "B", "A"], "y": [0, 1, 0]})

    # Modifying protected target column fails validation.
    cfg_target = PreprocessingConfig(
        name="Target Violation",
        target_column="y",
        steps=[
            PreprocessingStepConfig(
                id="s1",
                category="scaling",
                operation="standard_scale",
                columns=["y"],
            )
        ],
    )
    res_target = validate_preprocessing_config(cfg_target, df)
    assert res_target["valid"] is False
    assert any(e["code"] == "TARGET_PROTECTED" for e in res_target["errors"])

    # Invalid step ordering (scaling before missing values) fails validation.
    cfg_order = PreprocessingConfig(
        name="Bad Order",
        target_column="y",
        steps=[
            PreprocessingStepConfig(
                id="s1", category="scaling", operation="standard_scale", columns=["age"]
            ),
            PreprocessingStepConfig(
                id="s2", category="missing_values", operation="impute_median", columns=["age"]
            ),
        ],
    )
    res_order = validate_preprocessing_config(cfg_order, df)
    assert res_order["valid"] is False
    assert any(e["code"] == "INVALID_STEP_ORDER" for e in res_order["errors"])

    # Incompatible column type (scaling categorical column) fails validation.
    cfg_type = PreprocessingConfig(
        name="Wrong Type",
        target_column="y",
        steps=[
            PreprocessingStepConfig(
                id="s1", category="scaling", operation="standard_scale", columns=["city"]
            )
        ],
    )
    res_type = validate_preprocessing_config(cfg_type, df)
    assert res_type["valid"] is False
    assert any(e["code"] == "INCOMPATIBLE_COLUMN_TYPE" for e in res_type["errors"])
