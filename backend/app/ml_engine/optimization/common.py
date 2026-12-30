"""Shared enums, resource limits, and governance notes for hyperparameter optimization."""

from enum import StrEnum

OPTIMIZATION_SCHEMA_VERSION = "1.0"

# Default & hard resource limits enforced at execution layer (never frontend-only).
DEFAULT_MAX_TRIALS_TOTAL = 30
DEFAULT_MAX_TRIALS_PER_MODEL = 15
DEFAULT_MAX_GRID_COMBINATIONS = 64
DEFAULT_MAX_OPTIMIZATION_DURATION_SECONDS = 300

HARD_MAX_TRIALS_TOTAL = 200
HARD_MAX_TRIALS_PER_MODEL = 100
HARD_MAX_GRID_COMBINATIONS = 250
HARD_MAX_OPTIMIZATION_DURATION_SECONDS = 3600
HARD_MAX_MODELS_PER_OPTIMIZATION = 8
HARD_MAX_WORKERS = 4
HARD_MAX_FOLDS = 10
MAX_CONCURRENT_OPTIMIZATION_RUNS = 1

SELECTION_BIAS_NOTE = (
    "Hyperparameter optimization scores reflect cross-validation or validation-partition "
    "performance across multiple evaluated configurations. Because selecting the top score "
    "among many trials introduces optimistic selection bias, this score is NOT an unbiased "
    "estimate of final generalization performance. Held-out test data remains completely "
    "untouched and reserved for final evaluation (Milestone 9)."
)

NESTED_CV_NOTE = (
    "Nested cross-validation (outer CV for unbiased generalization estimation, inner CV for "
    "hyperparameter selection) is not enabled by default in local Milestone 8 runs to keep "
    "laptop CPU runtimes practical. When a 3-way train/validation/test split exists, users "
    "may optionally evaluate the selected configuration on the independent development "
    "validation partition while keeping the held-out test set untouched."
)


class OptimizationMethod(StrEnum):
    GRID_SEARCH = "grid_search"
    RANDOM_SEARCH = "random_search"
    OPTUNA_TPE = "optuna_tpe"


class OptimizationProfile(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    THOROUGH = "thorough"
    CUSTOM = "custom"


class PruningStrategy(StrEnum):
    NONE = "none"
    MEDIAN = "median"
    PERCENTILE = "percentile"


class OptimizationRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class OptimizationStage(StrEnum):
    QUEUED = "queued"
    LOADING_DATA = "loading_data"
    BASELINE_EVALUATION = "baseline_evaluation"
    OPTIMIZING = "optimizing"
    RANKING = "ranking"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class TrialStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PRUNED = "pruned"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


TERMINAL_OPTIMIZATION_STATUSES: frozenset[str] = frozenset(
    {
        OptimizationRunStatus.COMPLETED.value,
        OptimizationRunStatus.PARTIALLY_COMPLETED.value,
        OptimizationRunStatus.FAILED.value,
        OptimizationRunStatus.CANCELLED.value,
        OptimizationRunStatus.INTERRUPTED.value,
    }
)

ACTIVE_OPTIMIZATION_STATUSES: tuple[str, ...] = (
    OptimizationRunStatus.PENDING.value,
    OptimizationRunStatus.RUNNING.value,
    OptimizationRunStatus.CANCELLING.value,
)
