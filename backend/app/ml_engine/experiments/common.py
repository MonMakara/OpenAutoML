"""Shared constants, enums, resource limits, and exceptions for ML experiment configuration."""

from enum import StrEnum

from app.ml_engine.exceptions import DatasetError

EXPERIMENT_SCHEMA_VERSION = "1.0"

# Practical resource bounds for splitting, CV, metrics, and future training config.
MIN_DATASET_ROWS_FOR_ML = 10
MAX_CV_FOLDS = 20
MIN_CV_FOLDS = 2
MAX_CV_REPEATS = 10
MIN_CV_REPEATS = 1
MAX_ADDITIONAL_METRICS = 10
MAX_TRAINING_DURATION_SECONDS = 3600
MIN_TRAINING_DURATION_SECONDS = 30
MAX_CPU_WORKERS = 16
MAX_MEMORY_BUDGET_MB = 32768
MIN_MEMORY_BUDGET_MB = 256
MAX_CANDIDATE_MODELS = 20
MAX_CLASS_CARDINALITY_CLASSIFICATION = 50
DEFAULT_RANDOM_STATE = 42


class ProblemType(StrEnum):
    """Supported supervised tabular ML problem types in OpenAutoML."""

    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"


UNSUPPORTED_PROBLEM_TYPES: tuple[dict[str, str], ...] = (
    {
        "id": "multilabel_classification",
        "label": "Multilabel Classification",
        "status": "unsupported",
        "reason": "Requires multiple simultaneous target columns; OpenAutoML currently supports single-target supervised tabular tasks.",
    },
    {
        "id": "multi_output_regression",
        "label": "Multi-Output Regression",
        "status": "unsupported",
        "reason": "Requires multiple numerical target columns; single-target regression is supported.",
    },
    {
        "id": "clustering",
        "label": "Unsupervised Clustering",
        "status": "unsupported",
        "reason": "Unsupervised workflows without a target variable are not yet implemented.",
    },
    {
        "id": "time_series_forecasting",
        "label": "Time Series Forecasting Engine",
        "status": "unsupported",
        "reason": "Chronological splitting supports tabular supervised data with dates, not autoregressive forecasting engines.",
    },
    {
        "id": "anomaly_detection",
        "label": "Unsupervised Anomaly Detection",
        "status": "unsupported",
        "reason": "Outlier inspection is available in EDA, but dedicated anomaly-detection training is not yet implemented.",
    },
)


class ExperimentStatus(StrEnum):
    """Honest configuration lifecycle states (training states belong to Milestone 6)."""

    DRAFT = "draft"
    INVALID = "invalid"
    READY_FOR_TRAINING = "ready_for_training"


class ExperimentError(DatasetError):
    """Base exception for ML experiment configuration and data splitting errors."""


class ExperimentConfigError(ExperimentError):
    """Raised when an experiment configuration has invalid parameters or options."""


class ExperimentCompatibilityError(ExperimentError):
    """Raised when an experiment configuration is incompatible with the dataset or preprocessing."""


class SplitInfeasibleError(ExperimentError):
    """Raised when requested split or CV constraints cannot be satisfied mathematically."""
