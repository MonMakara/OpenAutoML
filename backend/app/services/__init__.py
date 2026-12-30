"""Business logic services and shared dataset integration interfaces."""

from app.services.dataset_access import DatasetAccessService, validate_dataset_id
from app.services.exceptions import (
    DatasetNotFoundError,
    DatasetNotReadyError,
    DatasetSizeLimitError,
    DatasetStorageMissingError,
    DatasetUnsupportedFormatError,
    DatasetValidationError,
    InvalidDatasetIdError,
    ServiceError,
)

__all__ = [
    "DatasetAccessService",
    "DatasetNotFoundError",
    "DatasetNotReadyError",
    "DatasetSizeLimitError",
    "DatasetStorageMissingError",
    "DatasetUnsupportedFormatError",
    "DatasetValidationError",
    "InvalidDatasetIdError",
    "ServiceError",
    "validate_dataset_id",
]
