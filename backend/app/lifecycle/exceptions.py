"""Domain exceptions for Milestone 12 experiment management, model registry & reproducibility."""


class LifecycleError(Exception):
    """Base domain exception for experiment lifecycle, registry, and reproducibility."""


class LifecycleNotFoundError(LifecycleError):
    """Raised when a requested version, registered model, lineage node, or reproduction is missing."""


class DatasetVersionError(LifecycleError):
    """Raised when dataset version creation, selection, or comparison fails validation."""


class ModelRegistryError(LifecycleError):
    """Raised when model registration, version compatibility, or lifecycle transition fails."""


class LineageError(LifecycleError):
    """Raised when artifact provenance traversal encounters invalid or excessive bounds."""


class ReproductionError(LifecycleError):
    """Raised when reproduction preflight checks, manifest validation, or execution cannot proceed."""


class ImportValidationError(LifecycleError):
    """Raised when an untrusted imported configuration or manifest fails strict validation."""


class ArtifactReferenceError(LifecycleError):
    """Raised when attempting to delete an entity or artifact still referenced by active records."""
