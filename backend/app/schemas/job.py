"""Pydantic v2 request and response schemas for Unified Job Management & System Telemetry APIs."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.jobs.models import JobAttemptView, JobEventView, JobSummaryView


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobActionRequest(_StrictModel):
    reason: str | None = Field(default=None, max_length=300)


class JobListResponse(BaseModel):
    items: list[JobSummaryView]
    total: int
    limit: int
    offset: int
    counts_by_status: dict[str, int]


class JobDetailResponse(BaseModel):
    job: JobSummaryView
    attempts: list[JobAttemptView]
    dependencies: dict[str, Any]
    request_config: dict[str, Any]
    execution_summary: dict[str, Any] | None = None
    resume_eligibility: dict[str, Any]
    retry_eligibility: dict[str, Any]
    related_route: str | None = None


class JobStatusResponse(BaseModel):
    id: str
    job_type: str
    display_name: str
    entity_id: str
    status: str
    current_stage: str | None = None
    progress_current: int | None = None
    progress_total: int | None = None
    attempt_number: int
    cancel_requested: bool
    cancellation_reason: str | None = None
    blocked_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    last_heartbeat_at: datetime | None = None
    duration_seconds: float | None = None
    liveness: dict[str, Any]


class JobEventsResponse(BaseModel):
    job_id: str
    items: list[JobEventView]
    total: int
    limit: int
    offset: int


class JobLogsResponse(BaseModel):
    job_id: str
    attempt_number: int | None = None
    source: str
    truncated: bool
    content: str


class JobAttemptsResponse(BaseModel):
    job_id: str
    items: list[JobAttemptView]


class JobActionResponse(BaseModel):
    job_id: str
    action: str
    status: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
