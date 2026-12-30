"""Exploratory Data Analysis (EDA) pure statistical & visualization-data modules.

All modules in this package are strictly read-only and web-framework-agnostic
(never importing FastAPI, Starlette, or SQLAlchemy). They never mutate the input
DataFrame and never perform preprocessing (imputation, scaling, encoding, or filtering).
"""

from app.ml_engine.eda.bivariate import compute_bivariate_analysis
from app.ml_engine.eda.common import (
    DEFAULT_HISTOGRAM_BINS,
    DEFAULT_MAX_CORRELATION_COLUMNS,
    DEFAULT_MAX_GROUPS,
    DEFAULT_MAX_SCATTER_POINTS,
    DEFAULT_MISSING_MATRIX_ROWS,
    DEFAULT_TOP_CATEGORIES,
    MAX_CORRELATION_COLUMNS,
    MAX_GROUPS,
    MAX_HISTOGRAM_BINS,
    MAX_MISSING_MATRIX_COLUMNS,
    MAX_MISSING_MATRIX_ROWS,
    MAX_SCATTER_POINTS,
    MAX_TOP_CATEGORIES,
    MIN_HISTOGRAM_BINS,
    MIN_TOP_CATEGORIES,
    EDAColumnNotFoundError,
    EDACompatibilityError,
    EDAParameterError,
    SamplingMetadata,
    deterministic_sample_df,
    ensure_columns_exist,
    round_or_none,
)
from app.ml_engine.eda.correlation import (
    DEFAULT_CORRELATION_THRESHOLD,
    compute_correlation_analysis,
)
from app.ml_engine.eda.descriptive import (
    DEFAULT_PERCENTILES,
    MAX_PERCENTILES,
    compute_boolean_descriptive,
    compute_categorical_descriptive,
    compute_column_descriptive,
    compute_datetime_descriptive,
    compute_numerical_descriptive,
)
from app.ml_engine.eda.exporter import (
    build_eda_export,
    build_safe_export_filename,
    sanitize_csv_cell,
)
from app.ml_engine.eda.insights import compute_statistical_insights
from app.ml_engine.eda.missing_values import (
    DEFAULT_MAX_PATTERNS,
    MAX_PATTERNS,
    compute_missing_value_analysis,
)
from app.ml_engine.eda.outliers import (
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_Z_THRESHOLD,
    MAX_IQR_MULTIPLIER,
    MAX_Z_THRESHOLD,
    MIN_IQR_MULTIPLIER,
    MIN_Z_THRESHOLD,
    compute_outlier_analysis,
)
from app.ml_engine.eda.target import compute_target_exploration
from app.ml_engine.eda.univariate import compute_univariate_analysis

__all__ = [
    "DEFAULT_CORRELATION_THRESHOLD",
    "DEFAULT_HISTOGRAM_BINS",
    "DEFAULT_IQR_MULTIPLIER",
    "DEFAULT_MAX_CORRELATION_COLUMNS",
    "DEFAULT_MAX_GROUPS",
    "DEFAULT_MAX_PATTERNS",
    "DEFAULT_MAX_SCATTER_POINTS",
    "DEFAULT_MISSING_MATRIX_ROWS",
    "DEFAULT_PERCENTILES",
    "DEFAULT_TOP_CATEGORIES",
    "DEFAULT_Z_THRESHOLD",
    "EDAColumnNotFoundError",
    "EDACompatibilityError",
    "EDAParameterError",
    "MAX_CORRELATION_COLUMNS",
    "MAX_GROUPS",
    "MAX_HISTOGRAM_BINS",
    "MAX_IQR_MULTIPLIER",
    "MAX_MISSING_MATRIX_COLUMNS",
    "MAX_MISSING_MATRIX_ROWS",
    "MAX_PATTERNS",
    "MAX_PERCENTILES",
    "MAX_SCATTER_POINTS",
    "MAX_TOP_CATEGORIES",
    "MAX_Z_THRESHOLD",
    "MIN_HISTOGRAM_BINS",
    "MIN_IQR_MULTIPLIER",
    "MIN_TOP_CATEGORIES",
    "MIN_Z_THRESHOLD",
    "SamplingMetadata",
    "build_eda_export",
    "build_safe_export_filename",
    "compute_bivariate_analysis",
    "compute_boolean_descriptive",
    "compute_categorical_descriptive",
    "compute_column_descriptive",
    "compute_correlation_analysis",
    "compute_datetime_descriptive",
    "compute_missing_value_analysis",
    "compute_numerical_descriptive",
    "compute_outlier_analysis",
    "compute_statistical_insights",
    "compute_target_exploration",
    "compute_univariate_analysis",
    "deterministic_sample_df",
    "ensure_columns_exist",
    "round_or_none",
    "sanitize_csv_cell",
]
