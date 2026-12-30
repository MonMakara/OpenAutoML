"""Dataset metadata repository interface and SQLAlchemy implementation.

Transaction ownership:
- Repository methods mutate the provided SQLAlchemy `Session` and call `flush()`
  to validate constraints and populate defaults, but NEVER call `commit()`.
- Application services own the transaction boundary (`commit()` / `rollback()`),
  allowing database changes and storage actions to be coordinated atomically.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from sqlalchemy import desc, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.database import DatabaseError
from app.models.dataset import Dataset, DatasetFormat, DatasetStatus, utc_now

DEFAULT_PAGE_LIMIT = 20
MAX_PAGE_LIMIT = 100


class DatasetConflictError(DatabaseError):
    """Raised when a dataset write violates a uniqueness or integrity constraint."""


@dataclass(frozen=True)
class DatasetCreateParams:
    """Validated metadata fields required to insert a dataset record."""

    display_name: str
    original_filename: str
    storage_key: str
    file_format: DatasetFormat | str
    file_size_bytes: int
    sha256_checksum: str
    row_count: int | None = None
    column_count: int | None = None
    status: DatasetStatus | str = DatasetStatus.UPLOADING


@dataclass(frozen=True)
class DatasetUpdateParams:
    """Optional metadata fields to update on an existing dataset record."""

    display_name: str | None = None
    row_count: int | None = None
    column_count: int | None = None
    status: DatasetStatus | str | None = None


@dataclass(frozen=True)
class DatasetPage:
    """Bounded page of dataset records returned by `list_datasets`."""

    items: list[Dataset]
    total: int
    limit: int
    offset: int


@runtime_checkable
class DatasetRepository(Protocol):
    """Persistence contract for dataset metadata operations."""

    def create(self, params: DatasetCreateParams) -> Dataset: ...

    def get_by_id(self, dataset_id: str) -> Dataset | None: ...

    def list_datasets(
        self,
        *,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
        status: DatasetStatus | str | None = None,
    ) -> DatasetPage: ...

    def update(self, dataset_id: str, params: DatasetUpdateParams) -> Dataset | None: ...

    def delete(self, dataset_id: str) -> bool: ...

    def exists(self, dataset_id: str) -> bool: ...


class SQLAlchemyDatasetRepository:
    """SQLAlchemy 2.x implementation of `DatasetRepository`."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, params: DatasetCreateParams) -> Dataset:
        """Stage and flush a new Dataset record without committing the transaction."""
        file_format = (
            params.file_format.value
            if isinstance(params.file_format, DatasetFormat)
            else str(params.file_format)
        )
        status_value = (
            params.status.value if isinstance(params.status, DatasetStatus) else str(params.status)
        )

        record = Dataset(
            display_name=params.display_name,
            original_filename=params.original_filename,
            storage_key=params.storage_key,
            file_format=file_format,
            file_size_bytes=params.file_size_bytes,
            sha256_checksum=params.sha256_checksum,
            row_count=params.row_count,
            column_count=params.column_count,
            status=status_value,
        )

        try:
            self._session.add(record)
            self._session.flush()
            return record
        except IntegrityError as exc:
            raise DatasetConflictError("Dataset metadata violates a database constraint.") from exc
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to create dataset metadata record.") from exc

    def get_by_id(self, dataset_id: str) -> Dataset | None:
        """Retrieve a dataset metadata record by UUID primary key."""
        try:
            return self._session.get(Dataset, dataset_id)
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to fetch dataset metadata record.") from exc

    def list_datasets(
        self,
        *,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
        status: DatasetStatus | str | None = None,
    ) -> DatasetPage:
        """Return a bounded, deterministically ordered page of datasets."""
        if limit < 1 or limit > MAX_PAGE_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_PAGE_LIMIT}, got {limit}.")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}.")

        status_value = (
            status.value
            if isinstance(status, DatasetStatus)
            else (str(status) if status is not None else None)
        )

        count_stmt = select(func.count(Dataset.id))
        items_stmt = select(Dataset)
        if status_value is not None:
            count_stmt = count_stmt.where(Dataset.status == status_value)
            items_stmt = items_stmt.where(Dataset.status == status_value)

        items_stmt = (
            items_stmt.order_by(desc(Dataset.created_at), desc(Dataset.id))
            .limit(limit)
            .offset(offset)
        )

        try:
            total = int(self._session.execute(count_stmt).scalar_one())
            items = list(self._session.execute(items_stmt).scalars().all())
            return DatasetPage(items=items, total=total, limit=limit, offset=offset)
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to list dataset metadata records.") from exc

    def update(self, dataset_id: str, params: DatasetUpdateParams) -> Dataset | None:
        """Update selected fields on an existing dataset record and flush."""
        record = self.get_by_id(dataset_id)
        if record is None:
            return None

        if params.display_name is not None:
            record.display_name = params.display_name
        if params.row_count is not None:
            record.row_count = params.row_count
        if params.column_count is not None:
            record.column_count = params.column_count
        if params.status is not None:
            record.status = (
                params.status.value
                if isinstance(params.status, DatasetStatus)
                else str(params.status)
            )
        record.updated_at = utc_now()

        try:
            self._session.flush()
            return record
        except IntegrityError as exc:
            raise DatasetConflictError("Dataset update violates a database constraint.") from exc
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to update dataset metadata record.") from exc

    def delete(self, dataset_id: str) -> bool:
        """Delete a dataset record by ID and flush. Returns True if removed."""
        record = self.get_by_id(dataset_id)
        if record is None:
            return False

        try:
            self._session.delete(record)
            self._session.flush()
            return True
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to delete dataset metadata record.") from exc

    def exists(self, dataset_id: str) -> bool:
        """Check whether a dataset record with the given ID exists."""
        stmt = select(Dataset.id).where(Dataset.id == dataset_id).limit(1)
        try:
            return self._session.execute(stmt).scalar_one_or_none() is not None
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to check dataset existence.") from exc
