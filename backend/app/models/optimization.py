"""SQLAlchemy ORM models for hyperparameter optimization runs, trials, and refit artifacts."""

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
from app.ml_engine.optimization.common import (
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.models.dataset import UTCDateTime, utc_now


class OptimizationRun(Base):
    """Persistent hyperparameter optimization run metadata and immutable config snapshot."""

    __tablename__ = "optimization_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'cancelling', 'completed', "
            "'partially_completed', 'failed', 'cancelled', 'interrupted')",
            name="valid_optimization_run_status",
        ),
        Index("ix_opt_runs_experiment_created", "experiment_id", "created_at", "id"),
        Index("ix_opt_runs_dataset_created", "dataset_id", "created_at", "id"),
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
    problem_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    profile: Mapped[str] = mapped_column(String(32), nullable=False, default="balanced")
    method: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    primary_metric: Mapped[str] = mapped_column(String(64), nullable=False)
    direction: Mapped[str] = mapped_column(String(16), nullable=False, default="maximize")
    evaluation_source: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=OptimizationRunStatus.PENDING.value,
        index=True,
    )
    current_stage: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=OptimizationStage.QUEUED.value,
    )
    current_model_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    current_trial_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_fold: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_folds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    completed_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pruned_trials: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    best_trial_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    best_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    selected_trial_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    resumed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    resume_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_config_json: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    ranking_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    work_estimate_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class OptimizationTrial(Base):
    """Per-trial hyperparameter configuration, validation metrics, fold results, and status."""

    __tablename__ = "optimization_trials"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'pruned', 'cancelled', 'interrupted')",
            name="valid_optimization_trial_status",
        ),
        Index("ix_opt_trials_run_number", "optimization_run_id", "trial_number"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    optimization_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("optimization_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    trial_number: Mapped[int] = mapped_column(Integer, nullable=False)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    is_baseline: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_default_reference: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=TrialStatus.PENDING.value, index=True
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
    early_stopping_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    pruning_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    fit_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    validation_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utc_now, onupdate=utc_now
    )


class OptimizationArtifact(Base):
    """Trusted internal fitted pipeline artifact produced from an optimized trial refit."""

    __tablename__ = "optimization_artifacts"
    __table_args__ = (
        CheckConstraint("size_bytes > 0", name="positive_opt_artifact_size"),
        Index("ix_opt_artifacts_run_created", "optimization_run_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    optimization_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("optimization_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    trial_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("optimization_trials.id", ondelete="CASCADE"),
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
