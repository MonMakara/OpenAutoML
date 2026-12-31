"""SQLAlchemy ORM models for ML experiments, split manifests, and immutable snapshots."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import Boolean, CheckConstraint, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.ml_engine.experiments.common import ExperimentStatus
from app.models.dataset import UTCDateTime, utc_now


class Experiment(Base):
    """Editable ML experiment configuration record (distinct from snapshots & future runs)."""

    __tablename__ = "experiments"
    __table_args__ = (
        CheckConstraint(
            "problem_type IN ('binary_classification', 'multiclass_classification', 'regression')",
            name="valid_problem_type",
        ),
        CheckConstraint(
            "status IN ('draft', 'invalid', 'ready_for_training')",
            name="valid_experiment_status",
        ),
        CheckConstraint("version >= 1", name="positive_experiment_version"),
        Index("ix_experiments_dataset_updated", "dataset_id", "updated_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    preprocessing_config_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("preprocessing_configurations.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    preprocessing_config_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    target_column: Mapped[str] = mapped_column(String(256), nullable=False)
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=ExperimentStatus.DRAFT.value,
        index=True,
    )
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    latest_split_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    dataset_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    is_archived: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0", index=True
    )
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    is_pinned: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0", index=True
    )
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class DatasetSplit(Base):
    """Metadata index for a reproducible dataset split manifest stored in LocalStorageService."""

    __tablename__ = "dataset_splits"
    __table_args__ = (
        CheckConstraint("train_count >= 0", name="non_neg_train_count"),
        CheckConstraint("validation_count >= 0", name="non_neg_val_count"),
        CheckConstraint("test_count >= 0", name="non_neg_test_count"),
        CheckConstraint("excluded_count >= 0", name="non_neg_excluded_count"),
        Index("ix_dataset_splits_experiment_created", "experiment_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_version: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    random_state: Mapped[int | None] = mapped_column(Integer, nullable=True)
    manifest_storage_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    train_count: Mapped[int] = mapped_column(Integer, nullable=False)
    validation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    test_count: Mapped[int] = mapped_column(Integer, nullable=False)
    excluded_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    quality_summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)


class ExperimentSnapshot(Base):
    """Immutable frozen snapshot preserving experiment + preprocessing config at a point in time."""

    __tablename__ = "experiment_snapshots"
    __table_args__ = (
        Index("ix_experiment_snapshots_exp_created", "experiment_id", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_version: Mapped[int] = mapped_column(Integer, nullable=False)
    split_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    snapshot_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
