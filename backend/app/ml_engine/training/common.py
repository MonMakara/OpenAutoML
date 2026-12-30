"""Shared constants, enums, and bounds for the OpenAutoML model training engine."""

from enum import StrEnum

TRAINING_SCHEMA_VERSION = "1.0"
MAX_CANDIDATE_MODELS_PER_RUN = 15
MAX_CONCURRENT_TRAINING_RUNS = 1
MAX_ARTIFACT_SIZE_BYTES = 100 * 1024 * 1024  # 100 MiB per serialized pipeline bundle
MAX_SYNTHETIC_SAMPLE_MULTIPLIER = 10  # Cap oversampling / SMOTE expansion safely
MAX_RESAMPLED_ROWS = 250_000


class TrainingRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


TERMINAL_RUN_STATUSES: frozenset[str] = frozenset(
    {
        TrainingRunStatus.COMPLETED.value,
        TrainingRunStatus.PARTIALLY_COMPLETED.value,
        TrainingRunStatus.FAILED.value,
        TrainingRunStatus.CANCELLED.value,
        TrainingRunStatus.INTERRUPTED.value,
    }
)


class CandidateStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class TrainingStage(StrEnum):
    QUEUED = "queued"
    INITIALIZING = "initializing"
    LOADING_DATA = "loading_data"
    TRAINING_CANDIDATES = "training_candidates"
    COMPARING_CANDIDATES = "comparing_candidates"
    REFITTING_SELECTED = "refitting_selected"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class EvaluationSource(StrEnum):
    CROSS_VALIDATION = "cross_validation"
    VALIDATION_PARTITION = "validation_partition"
    DEVELOPMENT_REFIT = "development_refit"


class TrainingProfile(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    THOROUGH = "thorough"
    CUSTOM = "custom"


CLASSIFICATION_PROBLEM_TYPES: frozenset[str] = frozenset(
    {"binary_classification", "multiclass_classification"}
)
REGRESSION_PROBLEM_TYPES: frozenset[str] = frozenset({"regression"})


def is_classification_problem(problem_type: str) -> bool:
    return problem_type in CLASSIFICATION_PROBLEM_TYPES


def is_regression_problem(problem_type: str) -> bool:
    return problem_type in REGRESSION_PROBLEM_TYPES


def task_family_for_problem_type(problem_type: str) -> str:
    """Map an ExperimentConfig problem_type string to its shared training task_family."""
    if is_classification_problem(problem_type):
        return "classification"
    if is_regression_problem(problem_type):
        return "regression"
    raise ValueError(f"Unsupported supervised problem type '{problem_type}'.")
