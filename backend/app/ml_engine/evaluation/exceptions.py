"""Domain exception hierarchy for unified model evaluation and comparison."""


class EvaluationError(Exception):
    """Base exception for evaluation engine errors."""

    code: str = "EVALUATION_ERROR"


class EvaluationCompatibilityError(EvaluationError):
    """Raised when datasets, tasks, schemas, or evaluation sources are incompatible."""

    code: str = "EVALUATION_COMPATIBILITY_ERROR"


class EvaluationSourceError(EvaluationError):
    """Raised when an invalid or disallowed evaluation source is requested."""

    code: str = "EVALUATION_SOURCE_ERROR"


class ArtifactValidationError(EvaluationError):
    """Raised when a trusted model artifact fails schema, task, or integrity validation."""

    code: str = "ARTIFACT_VALIDATION_ERROR"


class HeldOutEvaluationError(EvaluationError):
    """Raised when held-out test evaluation violates leakage or confirmation safeguards."""

    code: str = "HELD_OUT_EVALUATION_ERROR"


class EvaluationExecutionError(EvaluationError):
    """Raised when prediction or metric evaluation fails during execution."""

    code: str = "EVALUATION_EXECUTION_ERROR"
