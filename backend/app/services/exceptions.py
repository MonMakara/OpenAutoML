"""Shared service-layer domain exceptions mapped cleanly to HTTP error responses."""


class ServiceError(Exception):
    """Base application service exception with stable machine-readable code and HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "SERVICE_ERROR",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class InvalidDatasetIdError(ServiceError):
    """Raised when a supplied dataset identifier is not a valid UUID."""

    def __init__(self, message: str = "Invalid dataset identifier format.") -> None:
        super().__init__(message, code="INVALID_DATASET_ID", status_code=422)


class DatasetNotFoundError(ServiceError):
    """Raised when no dataset metadata record exists for the requested ID."""

    def __init__(self, message: str = "Dataset not found.") -> None:
        super().__init__(message, code="DATASET_NOT_FOUND", status_code=404)


class DatasetNotReadyError(ServiceError):
    """Raised when an operation requires a dataset in `ready` state."""

    def __init__(self, message: str = "Dataset is not ready for this operation.") -> None:
        super().__init__(message, code="DATASET_NOT_READY", status_code=409)


class DatasetValidationError(ServiceError):
    """Raised when dataset structure or contents fail domain validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="DATASET_VALIDATION_ERROR", status_code=422)


class DatasetUnsupportedFormatError(ServiceError):
    """Raised when a dataset file format is not supported."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="UNSUPPORTED_DATASET_FORMAT", status_code=415)


class DatasetSizeLimitError(ServiceError):
    """Raised when an upload or dataset exceeds configured size or storage capacity limits."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="DATASET_TOO_LARGE", status_code=413)


class DatasetStorageMissingError(ServiceError):
    """Raised when a ready dataset record has no corresponding backing file in storage."""

    def __init__(
        self,
        message: str = "Stored dataset file is currently unavailable.",
    ) -> None:
        super().__init__(message, code="DATASET_STORAGE_MISSING", status_code=500)
