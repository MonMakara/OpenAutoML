"""Shared constants, domain exceptions, stage ordering, and limits for preprocessing."""

from app.ml_engine.exceptions import DatasetError

# Schema version for declarative JSON preprocessing configurations.
PREPROCESSING_SCHEMA_VERSION = "1.0"

# Practical resource bounds protecting memory, CPU, and API payload sizes.
MAX_PREPROCESSING_STEPS = 30
MAX_GENERATED_FEATURES = 500
MAX_ONEHOT_CARDINALITY = 50
MAX_POLY_DEGREE = 3
MAX_POLY_COLUMNS = 5
MAX_INTERACTION_PAIRS = 15
MAX_BINNING_BINS = 20
MIN_BINNING_BINS = 2
MAX_PREVIEW_ROWS_SAMPLE = 2000
MAX_PREVIEW_DISPLAY_ROWS = 25
MAX_CONFIG_IMPORT_BYTES = 256 * 1024  # 256 KiB JSON config cap

# Canonical dependency stage ordering for transformation steps.
# Lower numbers execute earlier; steps in the same stage may be freely ordered.
STEP_STAGE_ORDER: dict[str, int] = {
    "column_management": 10,
    "duplicates": 20,
    "missing_values": 30,
    "outliers": 40,
    "feature_engineering": 50,
    "transformations": 60,
    "encoding": 70,
    "scaling": 80,
}

# Steps that mutate row counts (Stage A: training/dataset preparation only; never inference).
ROW_LEVEL_OPERATIONS: frozenset[str] = frozenset(
    {
        "drop_duplicates",
        "drop_missing_rows",
        "drop_missing_target",
        "remove_outlier_rows",
    }
)

# Operations that learn statistics from data (must fit on training splits only).
LEARNED_OPERATIONS: frozenset[str] = frozenset(
    {
        "impute_mean",
        "impute_median",
        "impute_most_frequent",
        "iqr_clip",
        "zscore_flag",
        "one_hot_encode",
        "ordinal_encode",
        "rare_category_group",
        "standard_scale",
        "minmax_scale",
        "robust_scale",
        "maxabs_scale",
        "yeo_johnson",
        "box_cox",
        "quantile_binning",
        "polynomial_features",
    }
)


class PreprocessingError(DatasetError):
    """Base exception for preprocessing configuration or execution failures."""


class PreprocessingConfigError(PreprocessingError):
    """Raised when a preprocessing configuration is structurally or semantically invalid."""


class PreprocessingCompatibilityError(PreprocessingError):
    """Raised when a configuration is incompatible with the target dataset's schema or types."""


class PreprocessingDomainError(PreprocessingError):
    """Raised when a mathematical transformation's domain constraint is violated."""
