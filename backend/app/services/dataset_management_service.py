"""Dataset upload and lifecycle management application service (AML-021).

Transaction & Storage Consistency:
- This service owns DB transaction boundaries (`session.commit()` / `session.rollback()`).
- Uploaded streams are persisted incrementally through `StorageService.save_stream()`
  under a random UUID key, validated with `load_dataset()`, and only then committed
  to SQLite. Any validation or DB failure rolls back the DB session and deletes
  the stored file so no orphaned files or dangling DB records remain.
"""

from collections.abc import Iterator
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import BinaryIO

from sqlalchemy.orm import Session

from app.core.config import ALLOWED_DATASET_EXTENSIONS, Settings, get_settings
from app.core.database import DatabaseError
from app.core.storage import (
    StorageCapacityError,
    StorageError,
    StorageService,
    sanitize_filename,
)
from app.ml_engine.dataset_loader import load_dataset
from app.ml_engine.exceptions import (
    DatasetError,
    DatasetTooLargeError,
    UnsupportedFileTypeError,
)
from app.models.dataset import Dataset, DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import (
    DEFAULT_PAGE_LIMIT,
    DatasetCreateParams,
    DatasetPage,
    DatasetRepository,
    DatasetUpdateParams,
)
from app.services.dataset_access import DatasetAccessService, validate_dataset_id
from app.services.exceptions import (
    DatasetNotFoundError,
    DatasetSizeLimitError,
    DatasetUnsupportedFormatError,
    DatasetValidationError,
    ServiceError,
)

logger = logging.getLogger(__name__)

MAX_DISPLAY_NAME_LENGTH = 120
_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_MEDIA_TYPES: dict[str, str] = {
    DatasetFormat.CSV.value: "text/csv; charset=utf-8",
    DatasetFormat.XLSX.value: ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
}


@dataclass(frozen=True)
class DatasetDownloadInfo:
    """Validated metadata required to stream an original dataset file safely."""

    storage_key: str
    download_filename: str
    media_type: str
    file_size_bytes: int


def _validate_display_name(raw_name: str) -> str:
    """Validate a user-supplied dataset display name and forbid path syntax."""
    cleaned = raw_name.strip()
    if not cleaned:
        raise DatasetValidationError("Display name cannot be blank.")
    if len(cleaned) > MAX_DISPLAY_NAME_LENGTH:
        raise DatasetValidationError(
            f"Display name must be at most {MAX_DISPLAY_NAME_LENGTH} characters."
        )
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise DatasetValidationError("Display name cannot contain path separators or '..'.")
    if any(ord(ch) < 32 for ch in cleaned):
        raise DatasetValidationError("Display name cannot contain control characters.")
    return cleaned


def _default_display_name(sanitized_filename: str) -> str:
    """Derive a clean default display name from a sanitized uploaded filename."""
    stem = Path(sanitized_filename).stem.strip()
    candidate = stem if stem else sanitized_filename
    return candidate[:MAX_DISPLAY_NAME_LENGTH]


class DatasetManagementService:
    """Coordinates dataset uploads, metadata persistence, and lifecycle operations."""

    def __init__(
        self,
        *,
        session: Session,
        repository: DatasetRepository,
        storage: StorageService,
        settings: Settings | None = None,
    ) -> None:
        self._session = session
        self._repository = repository
        self._storage = storage
        self._settings = settings or get_settings()

    def _safe_cleanup_stored_file(self, category: str, storage_key: str) -> None:
        """Best-effort removal of a stored file after a failed upload or DB error."""
        try:
            self._storage.delete_file(category, storage_key)
        except StorageError:
            logger.exception("Failed to clean up stored file %s in %s", storage_key, category)

    def upload_dataset(
        self,
        *,
        file_stream: BinaryIO,
        original_filename: str,
        display_name: str | None = None,
    ) -> Dataset:
        """Validate, store, parse, and register an uploaded CSV or XLSX dataset.

        Never trusts client MIME types or uses user filenames as filesystem paths.
        Enforces configured upload/storage limits incrementally while streaming and
        cleans up stored files if validation or database persistence fails.
        """
        try:
            sanitized_name = sanitize_filename(original_filename)
        except StorageError as exc:
            raise DatasetValidationError("A valid filename is required.") from exc

        extension = Path(sanitized_name).suffix.lower()
        if extension not in ALLOWED_DATASET_EXTENSIONS:
            supported = ", ".join(sorted(ALLOWED_DATASET_EXTENSIONS))
            raise DatasetUnsupportedFormatError(
                f"Unsupported file format '{extension or 'unknown'}'. Supported formats: {supported}."
            )

        resolved_display_name = (
            _validate_display_name(display_name)
            if display_name is not None and display_name.strip() != ""
            else _default_display_name(sanitized_name)
        )
        file_format = DatasetFormat.CSV if extension == ".csv" else DatasetFormat.XLSX

        try:
            stored_meta = self._storage.save_stream(
                "datasets",
                file_stream,
                extension=extension,
                max_file_size_bytes=self._settings.max_upload_size_bytes,
            )
        except StorageCapacityError as exc:
            raise DatasetSizeLimitError(str(exc)) from exc
        except StorageError as exc:
            if "empty" in str(exc).lower():
                raise DatasetValidationError("Uploaded dataset file is empty.") from exc
            logger.exception("Storage failure while saving uploaded dataset.")
            raise ServiceError(
                "Unable to store uploaded dataset.",
                code="STORAGE_ERROR",
                status_code=500,
            ) from exc

        storage_key = stored_meta.storage_key
        try:
            safe_path = self._storage.resolve_safe_path("datasets", storage_key)
            dataframe = load_dataset(
                safe_path,
                max_size_bytes=self._settings.max_upload_size_bytes,
                max_rows=self._settings.max_dataset_rows,
                max_columns=self._settings.max_dataset_columns,
                max_xlsx_uncompressed_bytes=self._settings.max_xlsx_uncompressed_bytes,
                max_xlsx_members=self._settings.max_xlsx_zip_members,
                max_xlsx_compression_ratio=self._settings.max_xlsx_compression_ratio,
            )
            row_count = int(len(dataframe))
            column_count = int(len(dataframe.columns))

            record = self._repository.create(
                DatasetCreateParams(
                    display_name=resolved_display_name,
                    original_filename=sanitized_name,
                    storage_key=storage_key,
                    file_format=file_format,
                    file_size_bytes=stored_meta.size_bytes,
                    sha256_checksum=stored_meta.sha256_checksum,
                    row_count=row_count,
                    column_count=column_count,
                    status=DatasetStatus.READY,
                )
            )
            self._session.commit()
            return record
        except UnsupportedFileTypeError as exc:
            self._session.rollback()
            self._safe_cleanup_stored_file("datasets", storage_key)
            raise DatasetUnsupportedFormatError(str(exc)) from exc
        except DatasetTooLargeError as exc:
            self._session.rollback()
            self._safe_cleanup_stored_file("datasets", storage_key)
            raise DatasetSizeLimitError(str(exc)) from exc
        except DatasetError as exc:
            self._session.rollback()
            self._safe_cleanup_stored_file("datasets", storage_key)
            raise DatasetValidationError(str(exc)) from exc
        except DatabaseError as exc:
            self._session.rollback()
            self._safe_cleanup_stored_file("datasets", storage_key)
            logger.exception("Database failure while persisting uploaded dataset metadata.")
            raise ServiceError(
                "Unable to save dataset metadata.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc
        except Exception:
            self._session.rollback()
            self._safe_cleanup_stored_file("datasets", storage_key)
            raise

    def list_datasets(
        self,
        *,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
        status: DatasetStatus | None = None,
    ) -> DatasetPage:
        """Return a bounded, deterministically ordered page of dataset metadata."""
        try:
            return self._repository.list_datasets(limit=limit, offset=offset, status=status)
        except ValueError as exc:
            raise DatasetValidationError(str(exc)) from exc
        except DatabaseError as exc:
            logger.exception("Database failure while listing datasets.")
            raise ServiceError(
                "Unable to list datasets.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc

    def get_dataset(self, dataset_id: str) -> Dataset:
        """Retrieve dataset metadata by UUID or raise 422/404 service error."""
        normalized_id = validate_dataset_id(dataset_id)
        try:
            record = self._repository.get_by_id(normalized_id)
        except DatabaseError as exc:
            logger.exception("Database failure while retrieving dataset metadata.")
            raise ServiceError(
                "Unable to retrieve dataset metadata.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc
        if record is None:
            raise DatasetNotFoundError()
        return record

    def rename_dataset(self, dataset_id: str, display_name: str) -> Dataset:
        """Update only the user-visible display_name while preserving storage_key and original_filename."""
        normalized_id = validate_dataset_id(dataset_id)
        validated_name = _validate_display_name(display_name)
        try:
            updated = self._repository.update(
                normalized_id,
                DatasetUpdateParams(display_name=validated_name),
            )
            if updated is None:
                raise DatasetNotFoundError()
            self._session.commit()
            return updated
        except DatasetNotFoundError:
            self._session.rollback()
            raise
        except DatabaseError as exc:
            self._session.rollback()
            logger.exception("Database failure while renaming dataset %s.", normalized_id)
            raise ServiceError(
                "Unable to update dataset display name.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc

    def prepare_download(self, dataset_id: str) -> DatasetDownloadInfo:
        """Validate dataset access and return safe streaming metadata for download.

        Original uploaded bytes are preserved untouched. Callers should be aware
        that original CSV/XLSX files may contain user-supplied spreadsheet formulas.
        """
        access = DatasetAccessService(
            repository=self._repository,
            storage=self._storage,
            settings=self._settings,
        )
        record, _safe_path = access.get_ready_dataset_path(dataset_id)
        safe_filename = sanitize_filename(record.original_filename)
        media_type = _MEDIA_TYPES.get(record.file_format, "application/octet-stream")
        return DatasetDownloadInfo(
            storage_key=record.storage_key,
            download_filename=safe_filename,
            media_type=media_type,
            file_size_bytes=record.file_size_bytes,
        )

    def stream_dataset_file(self, storage_key: str) -> Iterator[bytes]:
        """Yield original dataset bytes in chunks via containment-checked storage."""
        with self._storage.open_file("datasets", storage_key) as handle:
            while chunk := handle.read(_DOWNLOAD_CHUNK_SIZE):
                yield chunk

    def delete_dataset(self, dataset_id: str) -> str:
        """Safely delete a dataset's stored file and metadata record.

        Consistency policy:
        1. Mark record `deleting` and commit so concurrent readers immediately
           receive 409 instead of reading partially removed data.
        2. Delete the single stored file referenced by trusted `storage_key`
           (if already absent on disk, continue removing the orphaned DB record).
        3. If file deletion fails (e.g., permission error), raise 500 while
           leaving the record in `deleting` state for safe retry.
        4. Delete the DB record and commit.
        """
        normalized_id = validate_dataset_id(dataset_id)
        record = self.get_dataset(normalized_id)
        storage_key = record.storage_key

        try:
            self._repository.update(
                normalized_id,
                DatasetUpdateParams(status=DatasetStatus.DELETING),
            )
            self._session.commit()
        except DatabaseError as exc:
            self._session.rollback()
            logger.exception(
                "Database failure transitioning dataset %s to deleting.", normalized_id
            )
            raise ServiceError(
                "Unable to initiate dataset deletion.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc

        try:
            self._storage.delete_file("datasets", storage_key)
        except StorageError as exc:
            logger.exception("Storage failure deleting dataset file for %s.", normalized_id)
            raise ServiceError(
                "Unable to delete stored dataset file.",
                code="STORAGE_DELETE_ERROR",
                status_code=500,
            ) from exc

        try:
            self._repository.delete(normalized_id)
            self._session.commit()
        except DatabaseError as exc:
            self._session.rollback()
            logger.exception("Database failure removing dataset metadata %s.", normalized_id)
            raise ServiceError(
                "Unable to delete dataset metadata.",
                code="DATABASE_ERROR",
                status_code=500,
            ) from exc

        return normalized_id
