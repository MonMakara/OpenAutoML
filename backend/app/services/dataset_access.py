"""Shared dataset retrieval, state verification, and DataFrame loading service.

Used across both dataset management (AML-021: get/download) and dataset
inspection (AML-022: preview/analysis) so validation, storage containment,
and loader error translation live in one place.
"""

from pathlib import Path
from uuid import UUID

import pandas as pd

from app.core.config import Settings, get_settings
from app.core.storage import (
    InvalidStoragePathError,
    StorageError,
    StorageService,
)
from app.ml_engine.dataset_loader import load_dataset
from app.ml_engine.exceptions import (
    DatasetError,
    DatasetLimitExceededError,
    DatasetTooLargeError,
    UnsupportedFileTypeError,
)
from app.models.dataset import Dataset, DatasetStatus
from app.repositories.dataset_repository import DatasetRepository
from app.services.exceptions import (
    DatasetNotFoundError,
    DatasetNotReadyError,
    DatasetSizeLimitError,
    DatasetStorageMissingError,
    DatasetUnsupportedFormatError,
    DatasetValidationError,
    InvalidDatasetIdError,
)


def validate_dataset_id(dataset_id: str | UUID) -> str:
    """Validate and normalize a dataset UUID identifier."""
    if isinstance(dataset_id, UUID):
        return str(dataset_id)
    try:
        return str(UUID(str(dataset_id).strip()))
    except (ValueError, AttributeError) as exc:
        raise InvalidDatasetIdError() from exc


class DatasetAccessService:
    """Read-only shared boundary connecting metadata repository, storage, and dataset loader."""

    def __init__(
        self,
        repository: DatasetRepository,
        storage: StorageService,
        settings: Settings | None = None,
    ) -> None:
        self._repository = repository
        self._storage = storage
        self._settings = settings or get_settings()

    def get_dataset_or_raise(self, dataset_id: str | UUID) -> Dataset:
        """Retrieve a dataset metadata record or raise a structured service error."""
        normalized_id = validate_dataset_id(dataset_id)
        record = self._repository.get_by_id(normalized_id)
        if record is None:
            raise DatasetNotFoundError()
        return record

    def get_ready_dataset_path(self, dataset_id: str | UUID) -> tuple[Dataset, Path]:
        """Verify dataset is `ready` and resolve its verified local storage path."""
        record = self.get_dataset_or_raise(dataset_id)
        if record.status != DatasetStatus.READY.value:
            raise DatasetNotReadyError(
                f"Dataset cannot be accessed while status is '{record.status}'."
            )

        try:
            if not self._storage.exists("datasets", record.storage_key):
                raise DatasetStorageMissingError()
            safe_path = self._storage.resolve_safe_path("datasets", record.storage_key)
        except (InvalidStoragePathError, StorageError) as exc:
            raise DatasetStorageMissingError() from exc

        return record, safe_path

    def load_ready_dataframe(self, dataset_id: str | UUID) -> tuple[Dataset, pd.DataFrame]:
        """Load a `ready` dataset into a validated pandas DataFrame using configured limits."""
        record, safe_path = self.get_ready_dataset_path(dataset_id)
        try:
            dataframe = load_dataset(
                safe_path,
                max_size_bytes=self._settings.max_upload_size_bytes,
                max_rows=self._settings.max_dataset_rows,
                max_columns=self._settings.max_dataset_columns,
                max_xlsx_uncompressed_bytes=self._settings.max_xlsx_uncompressed_bytes,
                max_xlsx_members=self._settings.max_xlsx_zip_members,
                max_xlsx_compression_ratio=self._settings.max_xlsx_compression_ratio,
            )
        except UnsupportedFileTypeError as exc:
            raise DatasetUnsupportedFormatError(str(exc)) from exc
        except DatasetTooLargeError as exc:
            raise DatasetSizeLimitError(str(exc)) from exc
        except (DatasetLimitExceededError, DatasetError) as exc:
            raise DatasetValidationError(str(exc)) from exc
        except FileNotFoundError as exc:
            raise DatasetStorageMissingError() from exc

        return record, dataframe
