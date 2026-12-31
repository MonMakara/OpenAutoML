"""Shared constants, enums, hard resource limits, and governance notes for evaluation."""

from enum import StrEnum

EVALUATION_SCHEMA_VERSION = "1.0"

# Hard resource limits protecting local CPU, memory, storage & browser rendering
MAX_EVAL_OBSERVATIONS = 250_000
MAX_CURVE_POINTS = 250
MAX_CONFUSION_CLASSES = 30
MAX_DIAGNOSTIC_SAMPLES = 500
MAX_ERROR_EXAMPLES = 200
MAX_REPORT_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_CONCURRENT_EVALUATIONS = 1
DEFAULT_BOOTSTRAP_SAMPLES = 200
MAX_BOOTSTRAP_SAMPLES = 1000
MIN_BOOTSTRAP_OBSERVATIONS = 20
DEFAULT_CALIBRATION_BINS = 10
MIN_CALIBRATION_BINS = 3
MAX_CALIBRATION_BINS = 25
DEFAULT_THRESHOLD_GRID_POINTS = 101


class EvaluationSourceType(StrEnum):
    """Explicit evaluation data source distinguishing development vs. final test evidence."""

    TRAINING_DIAGNOSTICS = "training_diagnostics"
    CROSS_VALIDATION = "cross_validation"
    OUT_OF_FOLD = "out_of_fold"
    VALIDATION_PARTITION = "validation_partition"
    HELD_OUT_TEST = "held_out_test"


DEVELOPMENT_SOURCES: frozenset[str] = frozenset(
    {
        EvaluationSourceType.CROSS_VALIDATION.value,
        EvaluationSourceType.OUT_OF_FOLD.value,
        EvaluationSourceType.VALIDATION_PARTITION.value,
    }
)


class EvaluationStatus(StrEnum):
    """Lifecycle states for persisted model evaluations."""

    PENDING = "pending"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


TERMINAL_EVALUATION_STATUSES: frozenset[str] = frozenset(
    {
        EvaluationStatus.COMPLETED.value,
        EvaluationStatus.FAILED.value,
        EvaluationStatus.CANCELLED.value,
        EvaluationStatus.INTERRUPTED.value,
    }
)


class CalibrationMethod(StrEnum):
    """Supported development-only probability calibration methods."""

    NONE = "none"
    SIGMOID = "sigmoid"
    ISOTONIC = "isotonic"


class ThresholdObjective(StrEnum):
    """Supported development-only binary threshold selection objectives."""

    F1 = "f1"
    YOUDEN_J = "youden_j"
    BALANCED_ACCURACY = "balanced_accuracy"
    PRECISION_AT_RECALL = "precision_at_recall"


# Authoritative governance & honest statistical disclosure notes
HELD_OUT_GOVERNANCE_NOTE = (
    "The held-out test partition is intended to estimate generalization performance after all "
    "model selection, hyperparameter tuning, threshold selection, and calibration decisions have "
    "been finalized. Repeatedly revising models after inspecting test results makes subsequent "
    "test metrics optimistically biased; software tracking can warn about reuse but cannot "
    "prevent human-driven test-set leakage."
)

TEST_REUSE_WARNING_TEMPLATE = (
    "This held-out test partition (split {split_id}) has already been evaluated {prior_count} "
    "time(s) previously. If model choices were revised after viewing prior test metrics, this "
    "partition is no longer a pristine independent evaluation source."
)

DIAGNOSTIC_NON_CAUSAL_NOTE = (
    "Evaluation diagnostics and error patterns are observational summaries on the stated "
    "evaluation partition; they do not establish causation and do not by themselves certify "
    "safety, fairness, or production deployment readiness."
)

REPEATED_CV_DEPENDENCE_NOTE = (
    "Repeated cross-validation evaluates the same underlying observations across multiple "
    "correlated folds. Fold scores are not independent samples; summary dispersion reflects "
    "empirical fold variability rather than independent-sample standard errors."
)

ARTIFACT_TRUST_NOTE = (
    "Only internal OpenAutoML model artifacts verified by database ownership and SHA-256 "
    "digest are loaded. Checksum verification detects tampering or corruption but does not "
    "make arbitrary external pickle/joblib binaries safe to deserialize."
)
