"""Explicit domain exception hierarchy for the OpenAutoML training engine."""

from app.ml_engine.exceptions import DatasetError


class TrainingError(DatasetError):
    """Base exception for all model training domain errors."""


class TrainingConfigError(TrainingError):
    """Raised when a model or training run configuration is invalid."""


class ModelNotFoundError(TrainingError):
    """Raised when an unregistered or disallowed model identifier is requested."""


class ModelDependencyError(TrainingError):
    """Raised when an optional model dependency (e.g., xgboost) is unavailable."""


class TrainingCompatibilityError(TrainingError):
    """Raised when dataset, preprocessing, imbalance, or task settings conflict."""


class TrainingExecutionError(TrainingError):
    """Raised when estimator fitting or validation fails during training."""


class ArtifactIntegrityError(TrainingError):
    """Raised when an internal pipeline artifact fails checksum or schema verification."""
