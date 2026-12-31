"""SQLAlchemy ORM models for unified background jobs, attempts, dependencies, events & leases."""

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
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.dataset import UTCDateTime, utc_now

_JOB_TYPES_SQL = (
    "job_type IN ('training', 'optimization', 'evaluation', 'explainability', "
    "'refit', 'report_generation')"
)
_JOB_PRIORITIES_SQL = "priority IN ('low', 'normal', 'high')"
_JOB_STATUSES_SQL = (
    "status IN ('pending', 'queued', 'blocked', 'running', 'cancelling', "
    "'completed', 'partially_completed', 'failed', 'cancelled', 'interrupted', 'timed_out')"
)
_EVENT_SEVERITIES_SQL = "severity IN ('debug', 'info', 'warning', 'error')"


class BackgroundJob(Base):
    """Unified persistent background execution record (domain outputs remain in domain tables)."""

    __tablename__ = "background_jobs"
    __table_args__ = (
        CheckConstraint(_JOB_TYPES_SQL, name="ck_background_jobs_type"),
        CheckConstraint(_JOB_PRIORITIES_SQL, name="ck_background_jobs_priority"),
        CheckConstraint(_JOB_STATUSES_SQL, name="ck_background_jobs_status"),
        CheckConstraint("attempt_number >= 0", name="ck_background_jobs_attempt_nonneg"),
        CheckConstraint("max_retries >= 0", name="ck_background_jobs_retries_nonneg"),
        Index("ix_background_jobs_queue_order", "status", "priority_weight", "queued_at", "id"),
        Index("ix_background_jobs_type_status", "job_type", "status"),
        Index("ix_background_jobs_entity", "job_type", "entity_id"),
        Index("ix_background_jobs_created", "created_at", "id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True
    )
    experiment_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True, index=True
    )
    priority: Mapped[str] = mapped_column(String(16), nullable=False, default="normal")
    priority_weight: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    current_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    progress_current: Mapped[int | None] = mapped_column(Integer, nullable=True)
    progress_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_retries: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    worker_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    process_start_ticks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ownership_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True, unique=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cancellation_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    blocked_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    resume_capability: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    request_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    resource_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    execution_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    queued_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    next_retry_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=utc_now, onupdate=utc_now
    )


class JobAttempt(Base):
    """Execution attempt audit record with worker identity, fencing token, and log reference."""

    __tablename__ = "job_attempts"
    __table_args__ = (
        CheckConstraint("attempt_number >= 1", name="ck_job_attempts_number_pos"),
        CheckConstraint(_JOB_STATUSES_SQL, name="ck_job_attempts_status"),
        UniqueConstraint("job_id", "attempt_number", name="uq_job_attempts_job_num"),
        Index("ix_job_attempts_job_created", "job_id", "attempt_number"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("background_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="running")
    worker_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    process_start_ticks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ownership_token: Mapped[str] = mapped_column(String(64), nullable=False)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    log_storage_key: Mapped[str | None] = mapped_column(String(256), nullable=True)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class JobDependency(Base):
    """Explicit prerequisite link between two background jobs."""

    __tablename__ = "job_dependencies"
    __table_args__ = (
        UniqueConstraint("job_id", "depends_on_job_id", name="uq_job_dependencies_edge"),
        Index("ix_job_dependencies_parent", "depends_on_job_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("background_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    depends_on_job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("background_jobs.id", ondelete="CASCADE"), nullable=False
    )
    required_statuses_json: Mapped[str] = mapped_column(
        Text, nullable=False, default='["completed", "partially_completed"]'
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class JobEvent(Base):
    """Bounded structured lifecycle event emitted during job queuing, execution, and recovery."""

    __tablename__ = "job_events"
    __table_args__ = (
        CheckConstraint(_EVENT_SEVERITIES_SQL, name="ck_job_events_severity"),
        Index("ix_job_events_job_created", "job_id", "created_at", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("background_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    attempt_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("job_attempts.id", ondelete="SET NULL"), nullable=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="info")
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class SchedulerLease(Base):
    """Single-scheduler lease enforcing exclusive local scheduling ownership."""

    __tablename__ = "scheduler_leases"

    lease_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    scheduler_id: Mapped[str] = mapped_column(String(64), nullable=False)
    host_pid: Mapped[int] = mapped_column(Integer, nullable=False)
    acquired_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    heartbeat_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
