"""Domain exceptions for Milestone 13 model export, prediction, and local inference."""


class InferenceError(Exception):
    """Base domain exception for local inference, batch prediction, and model export."""


class InferenceNotFoundError(InferenceError):
    """Raised when a requested registered model, version, prediction run, or export is missing."""


class ModelResolutionError(InferenceError):
    """Raised when resolving a model version/alias fails due to policy, archival, or corruption."""


class InferenceArtifactError(InferenceError):
    """Raised when an internal fitted artifact is missing, tampered, or structurally invalid."""


class InferenceValidationError(InferenceError):
    """Raised when prediction inputs fail schema, type, bounds, or batch validation."""

    def __init__(self, message: str, *, field_errors: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.field_errors: list[dict[str, str]] = list(field_errors or [])


class BatchPredictionError(InferenceError):
    """Raised when batch upload, mapping, execution, or export encounters an error."""


class ModelExportError(InferenceError):
    """Raised when model export generation, verification, or packaging fails."""


class OnnxExportUnavailableError(ModelExportError):
    """Raised when ONNX export is unsupported for the environment or pipeline components."""
