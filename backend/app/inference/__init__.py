"""Pure model inference, local prediction, and safe model export domain package (Milestone 13).

Layer boundary rule (ADR-016):
Modules under `app.inference` must NEVER import `fastapi`, `starlette`, `subprocess`,
or raw `pickle`, and must never call `eval` or `exec`. Trusted internal artifact
deserialization is delegated strictly to `ClassificationArtifactStore.load_verified_artifact()`,
which verifies SHA-256 checksums before loading.
"""

from app.inference.exceptions import (
    BatchPredictionError,
    InferenceArtifactError,
    InferenceError,
    InferenceNotFoundError,
    InferenceValidationError,
    ModelExportError,
    ModelResolutionError,
    OnnxExportUnavailableError,
)

__all__ = [
    "BatchPredictionError",
    "InferenceArtifactError",
    "InferenceError",
    "InferenceNotFoundError",
    "InferenceValidationError",
    "ModelExportError",
    "ModelResolutionError",
    "OnnxExportUnavailableError",
]
