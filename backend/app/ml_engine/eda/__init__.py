"""Exploratory Data Analysis (EDA) pure statistical & visualization-data modules.

All modules in this package are strictly read-only and web-framework-agnostic
(never importing FastAPI, Starlette, or SQLAlchemy). They never mutate the input
DataFrame and never perform preprocessing (imputation, scaling, encoding, or filtering).
"""

from app.ml_engine.eda.common import (
    DEFAULT_HISTOGRAM_BINS,
    DEFAULT_MAX_CORRELATION_COLUMNS,
    DEFAULT_MAX_SCATTER_POINTS,
    DEFAULT_TOP_CATEGORIES,
    MAX_HISTOGRAM_BINS,
    MAX_SCATTER_POINTS,
    MAX_TOP_CATEGORIES,
    SamplingMetadata,
    deterministic_sample_df,
    ensure_columns_exist,
    round_or_none,
)

__all__ = [
    "DEFAULT_HISTOGRAM_BINS",
    "DEFAULT_MAX_CORRELATION_COLUMNS",
    "DEFAULT_MAX_SCATTER_POINTS",
    "DEFAULT_TOP_CATEGORIES",
    "MAX_HISTOGRAM_BINS",
    "MAX_SCATTER_POINTS",
    "MAX_TOP_CATEGORIES",
    "SamplingMetadata",
    "deterministic_sample_df",
    "ensure_columns_exist",
    "round_or_none",
]
