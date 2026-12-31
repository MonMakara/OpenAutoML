"""Unified job domain models, enums, status semantics, and resource contracts (Step 2 / AML-110)."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

JOB_SCHEMA_VERSION = "1.0"


class JobType(StrEnum):
    """Supported OpenAutoML background workload categories."""

    TRAINING = "training"
    OPTIMIZATION = "optimization"
    EVALUATION = "evaluation"
    EXPLAINABILITY = "explainability"
    REFIT = "refit"
    REPORT_GENERATION = "report_generation"


class JobPriority(StrEnum):
    """Configurable scheduling priority levels (higher weight schedules earlier)."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


PRIORITY_WEIGHTS: dict[JobPriority, int] = {
    JobPriority.LOW: 1,
    JobPriority.NORMAL: 2,
    JobPriority.HIGH: 3,
}


class JobStatus(StrEnum):
    """Authoritative lifecycle states for every OpenAutoML background job."""

    PENDING = "pending"
    QUEUED = "queued"
    BLOCKED = "blocked"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    TIMED_OUT = "timed_out"


JOB_STATUS_DEFINITIONS: dict[JobStatus, str] = {
    JobStatus.PENDING: "Job record persisted and awaiting dependency/queue intake.",
    JobStatus.QUEUED: "Job is eligible in the durable local queue awaiting scheduler dispatch.",
    JobStatus.BLOCKED: "Job is waiting on one or more unfinished prerequisite jobs.",
    JobStatus.RUNNING: "Job is actively owned and executing inside an isolated worker subprocess.",
    JobStatus.CANCELLING: "Cancellation has been requested; awaiting confirmed worker stop.",
    JobStatus.COMPLETED: "All requested workload units finished successfully.",
    JobStatus.PARTIALLY_COMPLETED: (
        "Workload completed with at least one valid unit (candidate/trial) and at least one "
        "failed or skipped unit."
    ),
    JobStatus.FAILED: "Job terminated with an unrecoverable error and produced no valid completion.",
    JobStatus.CANCELLED: "Job execution stopped cleanly after explicit cancellation request.",
    JobStatus.INTERRUPTED: (
        "Execution stopped unexpectedly (e.g., server restart or worker crash) before completion."
    ),
    JobStatus.TIMED_OUT: "Job exceeded its configured queue wait or execution timeout budget.",
}

TERMINAL_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.COMPLETED,
        JobStatus.PARTIALLY_COMPLETED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
        JobStatus.INTERRUPTED,
        JobStatus.TIMED_OUT,
    }
)

ACTIVE_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.PENDING,
        JobStatus.QUEUED,
        JobStatus.BLOCKED,
        JobStatus.RUNNING,
        JobStatus.CANCELLING,
    }
)

CANCELLABLE_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.PENDING,
        JobStatus.QUEUED,
        JobStatus.BLOCKED,
        JobStatus.RUNNING,
        JobStatus.CANCELLING,
    }
)

PARTIAL_COMPLETION_JOB_TYPES: frozenset[JobType] = frozenset(
    {
        JobType.TRAINING,
        JobType.OPTIMIZATION,
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobResourceSpec(_StrictModel):
    """Per-job resource reservation and timeout configuration (conservative local defaults)."""

    cpu_workers: int = Field(default=1, ge=1, le=8)
    blas_threads: int = Field(default=1, ge=1, le=4)
    timeout_seconds: int = Field(default=1800, ge=5, le=14_400)
    queue_timeout_seconds: int = Field(default=3600, ge=5, le=86_400)
    heartbeat_timeout_seconds: int = Field(default=90, ge=5, le=3600)
    max_retries: int = Field(default=1, ge=0, le=5)
    estimated_memory_mb: int = Field(default=512, ge=64, le=32_768)


class JobSubmissionSpec(_StrictModel):
    """Validated immutable submission contract for creating a unified background job."""

    schema_version: str = JOB_SCHEMA_VERSION
    job_type: JobType
    display_name: str = Field(..., min_length=1, max_length=160)
    entity_id: str = Field(..., min_length=1, max_length=64)
    dataset_id: str | None = Field(default=None, max_length=64)
    experiment_id: str | None = Field(default=None, max_length=64)
    priority: JobPriority = JobPriority.NORMAL
    request_config: dict[str, Any] = Field(default_factory=dict)
    resource_spec: JobResourceSpec = Field(default_factory=JobResourceSpec)
    dependency_job_ids: list[str] = Field(default_factory=list, max_length=20)
    idempotency_key: str | None = Field(default=None, max_length=128)
    confirmed_held_out_evaluation: bool = False

    @field_validator("display_name")
    @classmethod
    def _clean_display_name(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Job display_name cannot be empty.")
        return cleaned

    @field_validator("entity_id")
    @classmethod
    def _clean_entity_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(ch in cleaned for ch in ("/", "\\", "..", "\x00")):
            raise ValueError("Invalid entity_id format.")
        return cleaned

    @field_validator("dependency_job_ids")
    @classmethod
    def _dedup_dependencies(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in value:
            cleaned = str(raw).strip()
            if not cleaned or any(ch in cleaned for ch in ("/", "\\", "..", "\x00")):
                raise ValueError(f"Invalid dependency job identifier: {raw!r}")
            if cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return out


class JobAttemptView(BaseModel):
    """Read-only view of one execution attempt for a background job."""

    id: str
    job_id: str
    attempt_number: int
    status: str
    worker_id: str | None = None
    worker_pid: int | None = None
    process_start_ticks: int | None = None
    exit_code: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    log_storage_key: str | None = None
    started_at: datetime | None = None
    last_heartbeat_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = None


class JobEventView(BaseModel):
    """Read-only structured lifecycle event emitted by a job or worker."""

    id: int
    job_id: str
    attempt_id: str | None = None
    event_type: str
    severity: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class JobSummaryView(BaseModel):
    """API-safe summary of a unified background job (domain results remain in domain tables)."""

    id: str
    job_type: str
    display_name: str
    entity_id: str
    dataset_id: str | None = None
    experiment_id: str | None = None
    priority: str
    status: str
    current_stage: str | None = None
    progress_current: int | None = None
    progress_total: int | None = None
    attempt_number: int
    max_retries: int
    worker_id: str | None = None
    worker_pid: int | None = None
    cancel_requested: bool = False
    cancellation_reason: str | None = None
    blocked_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    retry_eligible: bool = False
    resume_capability: str = "none"
    resource_config: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    queued_at: datetime | None = None
    started_at: datetime | None = None
    last_heartbeat_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = None
