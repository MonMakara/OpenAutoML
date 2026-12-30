"""Leakage-safe, framework-agnostic data preprocessing & feature engineering engine.

Modules in this package never import FastAPI, Starlette, or SQLAlchemy, never mutate
input DataFrames in place, and never evaluate arbitrary user code.
"""

from app.ml_engine.preprocessing.common import (
    LEARNED_OPERATIONS,
    MAX_BINNING_BINS,
    MAX_CONFIG_IMPORT_BYTES,
    MAX_GENERATED_FEATURES,
    MAX_INTERACTION_PAIRS,
    MAX_ONEHOT_CARDINALITY,
    MAX_POLY_COLUMNS,
    MAX_POLY_DEGREE,
    MAX_PREPROCESSING_STEPS,
    MAX_PREVIEW_DISPLAY_ROWS,
    MAX_PREVIEW_ROWS_SAMPLE,
    MIN_BINNING_BINS,
    PREPROCESSING_SCHEMA_VERSION,
    ROW_LEVEL_OPERATIONS,
    STEP_STAGE_ORDER,
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
    PreprocessingError,
)

__all__ = [
    "LEARNED_OPERATIONS",
    "MAX_BINNING_BINS",
    "MAX_CONFIG_IMPORT_BYTES",
    "MAX_GENERATED_FEATURES",
    "MAX_INTERACTION_PAIRS",
    "MAX_ONEHOT_CARDINALITY",
    "MAX_POLY_COLUMNS",
    "MAX_POLY_DEGREE",
    "MAX_PREPROCESSING_STEPS",
    "MAX_PREVIEW_DISPLAY_ROWS",
    "MAX_PREVIEW_ROWS_SAMPLE",
    "MIN_BINNING_BINS",
    "PREPROCESSING_SCHEMA_VERSION",
    "ROW_LEVEL_OPERATIONS",
    "STEP_STAGE_ORDER",
    "PreprocessingCompatibilityError",
    "PreprocessingConfigError",
    "PreprocessingDomainError",
    "PreprocessingError",
]
