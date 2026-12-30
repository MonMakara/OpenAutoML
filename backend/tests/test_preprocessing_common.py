"""Tests for preprocessing architecture constants, stage ordering, and domain exceptions."""

from app.ml_engine.exceptions import DatasetError
from app.ml_engine.preprocessing import (
    LEARNED_OPERATIONS,
    MAX_GENERATED_FEATURES,
    MAX_PREPROCESSING_STEPS,
    PREPROCESSING_SCHEMA_VERSION,
    ROW_LEVEL_OPERATIONS,
    STEP_STAGE_ORDER,
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
    PreprocessingError,
)


def test_preprocessing_stage_order_enforces_valid_dependencies() -> None:
    assert STEP_STAGE_ORDER["column_management"] < STEP_STAGE_ORDER["duplicates"]
    assert STEP_STAGE_ORDER["duplicates"] < STEP_STAGE_ORDER["missing_values"]
    assert STEP_STAGE_ORDER["missing_values"] < STEP_STAGE_ORDER["outliers"]
    assert STEP_STAGE_ORDER["outliers"] < STEP_STAGE_ORDER["feature_engineering"]
    assert STEP_STAGE_ORDER["feature_engineering"] < STEP_STAGE_ORDER["transformations"]
    assert STEP_STAGE_ORDER["transformations"] < STEP_STAGE_ORDER["encoding"]
    assert STEP_STAGE_ORDER["encoding"] < STEP_STAGE_ORDER["scaling"]


def test_preprocessing_exceptions_and_bounds() -> None:
    assert issubclass(PreprocessingError, DatasetError)
    assert issubclass(PreprocessingConfigError, PreprocessingError)
    assert issubclass(PreprocessingCompatibilityError, PreprocessingError)
    assert issubclass(PreprocessingDomainError, PreprocessingError)
    assert PREPROCESSING_SCHEMA_VERSION == "1.0"
    assert MAX_PREPROCESSING_STEPS >= 10
    assert MAX_GENERATED_FEATURES >= 100
    assert "drop_duplicates" in ROW_LEVEL_OPERATIONS
    assert "standard_scale" in LEARNED_OPERATIONS
