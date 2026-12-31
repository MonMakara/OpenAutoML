"""SQLAlchemy ORM model for persistent model evaluation records (Milestone 9 / AML-090)."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.dataset import UTCDateTime, utc_now


class ModelEvaluation(Base):
    """Persisted comprehensive evaluation record (development or immutable held-out test)."""

    __tablename__ = "model_evaluations"
    __table_args__ = (
        CheckConstraint(
            "evaluation_source IN ('training_diagnostics', 'cross_validation', "
            "'out_of_fold', 'validation_partition', 'held_out_test')",
            name="ck_model_evaluations_source",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'failed', 'cancelled', 'interrupted')",
            name="ck_model_evaluations_status",
        ),
        Index(
            "ix_model_evaluations_dataset_split_source",
            "dataset_id",
            "split_id",
            "evaluation_source",
        ),
        Index("ix_model_evaluations_created", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    snapshot_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("experiment_snapshots.id", ondelete="SET NULL"),
        nullable=True,
    )
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    split_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    training_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("training_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    optimization_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("optimization_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    candidate_or_trial_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    artifact_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    artifact_source: Mapped[str | None] = mapped_column(String(24), nullable=True)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    name: Mapped[str] = mapped_column(String(140), nullable=False)
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False)
    evaluation_source: Mapped[str] = mapped_column(String(32), nullable=False)
    primary_metric: Mapped[str] = mapped_column(String(64), nullable=False)
    primary_metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    is_immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    idempotency_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    evaluation_config_version: Mapped[str] = mapped_column(
        String(16), nullable=False, default="1.0"
    )
    n_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unique_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    evaluation_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    threshold_config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    calibration_config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    diagnostics_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    diagnostics_storage_key: Mapped[str | None] = mapped_column(String(256), nullable=True)
    insights_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    test_reuse_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    software_versions_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )
