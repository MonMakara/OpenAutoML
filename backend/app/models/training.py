"""SQLAlchemy ORM models for training runs, candidate results, and trusted internal artifacts."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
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
from app.ml_engine.training.common import CandidateStatus, TrainingRunStatus, TrainingStage
from app.models.dataset import UTCDateTime, utc_now


class TrainingRun(Base):
    """Persistent classification (and future regression) training run record."""

    __tablename__ = "training_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'partially_completed', 'failed', 'cancelled', 'interrupted')",
            name="valid_training_run_status",
        ),
        Index("ix_training_runs_experiment_created", "experiment_id", "created_at", "id"),
        Index("ix_training_runs_dataset_created", "dataset_id", "created_at", "id"),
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
    split_id: Mapped[str] = mapped_column(String(36), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False)
    profile: Mapped[str] = mapped_column(String(32), nullable=False, default="balanced")
    primary_metric: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluation_source: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=TrainingRunStatus.PENDING.value,
        index=True,
    )
    current_stage: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=TrainingStage.QUEUED.value,
    )
    current_model_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    current_model_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    current_fold: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_folds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_config_json: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    comparison_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    selected_candidate_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class TrainingCandidate(Base):
    """Per-model execution status, metrics, and fold details within a training run."""

    __tablename__ = "training_candidates"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled', 'skipped')",
            name="valid_candidate_status",
        ),
        Index("ix_training_candidates_run_order", "training_run_id", "execution_order"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    training_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("training_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    execution_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    label: Mapped[str] = mapped_column(String(120), nullable=False)
    is_baseline: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=CandidateStatus.PENDING.value
    )
    evaluation_source: Mapped[str | None] = mapped_column(String(32), nullable=True)
    primary_metric_name: Mapped[str] = mapped_column(String(64), nullable=False)
    primary_metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    primary_metric_std: Mapped[float | None] = mapped_column(Float, nullable=True)
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    eligible_for_ranking: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ineligibility_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    total_folds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    successful_folds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_folds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    hyperparameters_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    effective_hyperparameters_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    fold_results_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    applied_adjustments_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    fit_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    validation_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class TrainingArtifact(Base):
    """Trusted internal fitted pipeline artifact indexed in SQLite and stored in storage/models."""

    __tablename__ = "training_artifacts"
    __table_args__ = (
        CheckConstraint("size_bytes > 0", name="positive_artifact_size"),
        Index("ix_training_artifacts_run_created", "training_run_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    training_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("training_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    candidate_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("training_candidates.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    experiment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("experiments.id", ondelete="CASCADE"),
        nullable=False,
    )
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    split_id: Mapped[str] = mapped_column(String(36), nullable=False)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    refit_partitions_json: Mapped[str] = mapped_column(Text, nullable=False)
    refit_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    held_out_test_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
