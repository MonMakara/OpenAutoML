"""Pure, leakage-safe ML experiment configuration and reproducible data splitting modules.

Modules in this package never import FastAPI, Starlette, or SQLAlchemy, never mutate
input DataFrames in place, and never execute model training.
"""

from app.ml_engine.experiments.common import (
    DEFAULT_RANDOM_STATE,
    EXPERIMENT_SCHEMA_VERSION,
    MAX_ADDITIONAL_METRICS,
    MAX_CANDIDATE_MODELS,
    MAX_CLASS_CARDINALITY_CLASSIFICATION,
    MAX_CPU_WORKERS,
    MAX_CV_FOLDS,
    MAX_CV_REPEATS,
    MAX_MEMORY_BUDGET_MB,
    MAX_TRAINING_DURATION_SECONDS,
    MIN_CV_FOLDS,
    MIN_CV_REPEATS,
    MIN_DATASET_ROWS_FOR_ML,
    MIN_MEMORY_BUDGET_MB,
    MIN_TRAINING_DURATION_SECONDS,
    UNSUPPORTED_PROBLEM_TYPES,
    ExperimentCompatibilityError,
    ExperimentConfigError,
    ExperimentError,
    ExperimentStatus,
    ProblemType,
    SplitInfeasibleError,
)

__all__ = [
    "DEFAULT_RANDOM_STATE",
    "EXPERIMENT_SCHEMA_VERSION",
    "MAX_ADDITIONAL_METRICS",
    "MAX_CANDIDATE_MODELS",
    "MAX_CLASS_CARDINALITY_CLASSIFICATION",
    "MAX_CPU_WORKERS",
    "MAX_CV_FOLDS",
    "MAX_CV_REPEATS",
    "MAX_MEMORY_BUDGET_MB",
    "MAX_TRAINING_DURATION_SECONDS",
    "MIN_CV_FOLDS",
    "MIN_CV_REPEATS",
    "MIN_DATASET_ROWS_FOR_ML",
    "MIN_MEMORY_BUDGET_MB",
    "MIN_TRAINING_DURATION_SECONDS",
    "UNSUPPORTED_PROBLEM_TYPES",
    "ExperimentCompatibilityError",
    "ExperimentConfigError",
    "ExperimentError",
    "ExperimentStatus",
    "ProblemType",
    "SplitInfeasibleError",
]
