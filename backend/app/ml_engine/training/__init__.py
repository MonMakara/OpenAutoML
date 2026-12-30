"""Pure, framework-agnostic ML training engine (shared core + classification specialization)."""

from app.ml_engine.training.common import (
    MAX_ARTIFACT_SIZE_BYTES,
    MAX_CANDIDATE_MODELS_PER_RUN,
    MAX_CONCURRENT_TRAINING_RUNS,
    TRAINING_SCHEMA_VERSION,
    CandidateStatus,
    EvaluationSource,
    TrainingProfile,
    TrainingRunStatus,
    TrainingStage,
)
from app.ml_engine.training.exceptions import (
    ArtifactIntegrityError,
    ModelDependencyError,
    ModelNotFoundError,
    TrainingCompatibilityError,
    TrainingConfigError,
    TrainingError,
    TrainingExecutionError,
)

__all__ = [
    "ArtifactIntegrityError",
    "CandidateStatus",
    "EvaluationSource",
    "MAX_ARTIFACT_SIZE_BYTES",
    "MAX_CANDIDATE_MODELS_PER_RUN",
    "MAX_CONCURRENT_TRAINING_RUNS",
    "ModelDependencyError",
    "ModelNotFoundError",
    "TRAINING_SCHEMA_VERSION",
    "TrainingCompatibilityError",
    "TrainingConfigError",
    "TrainingError",
    "TrainingExecutionError",
    "TrainingProfile",
    "TrainingRunStatus",
    "TrainingStage",
]
