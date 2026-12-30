"""SQLAlchemy ORM model for persisted declarative preprocessing configurations."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.dataset import UTCDateTime, utc_now


class PreprocessingConfiguration(Base):
    """Persisted, schema-versioned declarative preprocessing configuration.

    Stores strictly validated JSON configuration metadata — never executable code
    and never preview-fitted sklearn objects. Linked to `datasets.id` with
    `ON DELETE CASCADE` so deleting a dataset cleans up dependent configurations.
    """

    __tablename__ = "preprocessing_configurations"
    __table_args__ = (
        CheckConstraint("version >= 1", name="positive_version"),
        Index("ix_preprocessing_configurations_dataset_updated", "dataset_id", "updated_at", "id"),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    target_column: Mapped[str | None] = mapped_column(String(256), nullable=True)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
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
