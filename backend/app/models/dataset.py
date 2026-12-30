"""Dataset metadata ORM model and lifecycle enums.

Field lifecycle:
- Required at record creation: `display_name`, `original_filename`, `storage_key`,
  `file_format`, `file_size_bytes`, `sha256_checksum`, `status`.
- Auto-generated: `id` (UUID4 string, never derived from user filenames),
  `created_at` (UTC), `updated_at` (UTC).
- Optional / populated after dataset validation and parsing: `row_count`, `column_count`.

Raw dataset contents are intentionally NOT stored in the database; binary CSV/XLSX
files live on disk behind `LocalStorageService` referenced by `storage_key`.
"""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Index, Integer, String, TypeDecorator
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Store UTC timestamps and always return timezone-aware UTC datetimes.

    SQLite strips tzinfo when reading timestamps back; this decorator normalizes
    loaded values to UTC so SQLite and PostgreSQL behave identically.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class DatasetFormat(StrEnum):
    """Supported tabular dataset formats."""

    CSV = "csv"
    XLSX = "xlsx"


class DatasetStatus(StrEnum):
    """Explicit lifecycle states for a dataset record."""

    UPLOADING = "uploading"
    READY = "ready"
    FAILED = "failed"
    DELETING = "deleting"


class Dataset(Base):
    """Metadata record for an uploaded tabular dataset."""

    __tablename__ = "datasets"
    __table_args__ = (
        CheckConstraint("file_format IN ('csv', 'xlsx')", name="valid_file_format"),
        CheckConstraint("file_size_bytes > 0", name="positive_file_size"),
        CheckConstraint(
            "row_count IS NULL OR row_count >= 0",
            name="non_negative_row_count",
        ),
        CheckConstraint(
            "column_count IS NULL OR column_count >= 0",
            name="non_negative_column_count",
        ),
        CheckConstraint(
            "status IN ('uploading', 'ready', 'failed', 'deleting')",
            name="valid_status",
        ),
        Index("ix_datasets_created_at_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_key: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        unique=True,
        index=True,
    )
    file_format: Mapped[str] = mapped_column(String(10), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=DatasetStatus.UPLOADING.value,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )
