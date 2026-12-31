"""Unified Job Management & System Telemetry REST API endpoints (Step 23 / AML-110)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from app.core.database import DatabaseManager
from app.schemas import ErrorResponse
from app.schemas.job import (
    JobActionRequest,
    JobActionResponse,
    JobAttemptsResponse,
    JobDetailResponse,
    JobEventsResponse,
    JobListResponse,
    JobLogsResponse,
    JobStatusResponse,
)
from app.services.job_service import JobManagementService
from app.services.unified_job_runtime import UnifiedJobRuntime

router = APIRouter(tags=["jobs", "system"])

_COMMON_ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_job_service(request: Request) -> JobManagementService:
    db_manager: DatabaseManager = request.app.state.db_manager
    runtime: UnifiedJobRuntime = request.app.state.unified_job_runtime
    return JobManagementService(db_manager=db_manager, runtime=runtime)


@router.get("/api/jobs", response_model=JobListResponse, responses=_COMMON_ERRORS)
def list_jobs_endpoint(
    job_type: Annotated[str | None, Query()] = None,
    status: Annotated[str | None, Query()] = None,
    dataset_id: Annotated[str | None, Query()] = None,
    experiment_id: Annotated[str | None, Query()] = None,
    priority: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobListResponse:
    """List unified background jobs with filtering, pagination, and status counters."""
    return service.list_jobs(
        job_type=job_type,
        status=status,
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        priority=priority,
        limit=limit,
        offset=offset,
    )


@router.get("/api/jobs/{job_id}", response_model=JobDetailResponse, responses=_COMMON_ERRORS)
def get_job_detail_endpoint(
    job_id: str,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobDetailResponse:
    """Retrieve complete metadata, attempts, dependencies, and recovery eligibility for a job."""
    return service.get_job_detail(job_id)


@router.get("/api/jobs/{job_id}/status", response_model=JobStatusResponse, responses=_COMMON_ERRORS)
def get_job_status_endpoint(
    job_id: str,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobStatusResponse:
    """Lightweight polling endpoint for job status, progress, heartbeat, and worker liveness."""
    return service.get_job_status(job_id)


@router.get("/api/jobs/{job_id}/events", response_model=JobEventsResponse, responses=_COMMON_ERRORS)
def get_job_events_endpoint(
    job_id: str,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobEventsResponse:
    """Paginated structured lifecycle events for a background job."""
    return service.get_job_events(job_id, limit=limit, offset=offset)


@router.get("/api/jobs/{job_id}/logs", response_model=JobLogsResponse, responses=_COMMON_ERRORS)
def get_job_logs_endpoint(
    job_id: str,
    attempt_number: Annotated[int | None, Query(ge=1)] = None,
    max_bytes: Annotated[int, Query(ge=1024, le=65536)] = 32_768,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobLogsResponse:
    """Bounded, redacted worker log excerpt for the latest or specified attempt."""
    return service.get_job_logs(job_id, attempt_number=attempt_number, max_bytes=max_bytes)


@router.get(
    "/api/jobs/{job_id}/attempts", response_model=JobAttemptsResponse, responses=_COMMON_ERRORS
)
def get_job_attempts_endpoint(
    job_id: str,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobAttemptsResponse:
    """List execution attempt history for a background job."""
    return service.get_job_attempts(job_id)


@router.post(
    "/api/jobs/{job_id}/cancel", response_model=JobActionResponse, responses=_COMMON_ERRORS
)
def cancel_job_endpoint(
    job_id: str,
    payload: JobActionRequest | None = None,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobActionResponse:
    """Safely cancel a queued, blocked, or running job."""
    return service.cancel_job(job_id, reason=payload.reason if payload else None)


@router.post("/api/jobs/{job_id}/retry", response_model=JobActionResponse, responses=_COMMON_ERRORS)
def retry_job_endpoint(
    job_id: str,
    payload: JobActionRequest | None = None,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobActionResponse:
    """Manually retry an eligible failed/interrupted/timed-out job."""
    return service.retry_job(job_id, reason=payload.reason if payload else None)


@router.post(
    "/api/jobs/{job_id}/resume", response_model=JobActionResponse, responses=_COMMON_ERRORS
)
def resume_job_endpoint(
    job_id: str,
    payload: JobActionRequest | None = None,
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> JobActionResponse:
    """Resume an eligible interrupted/cancelled job honoring capability semantics."""
    return service.resume_job(job_id, reason=payload.reason if payload else None)


@router.get("/api/system/resources", responses=_COMMON_ERRORS)
def get_system_resources_endpoint(
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> dict[str, Any]:
    """Return genuine system, application, and worker telemetry with configured limits."""
    return service.get_system_resources()


@router.get("/api/system/workers", responses=_COMMON_ERRORS)
def get_system_workers_endpoint(
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> dict[str, Any]:
    """Return active isolated worker subprocesses and scheduler status."""
    return service.get_system_workers()


@router.get("/api/system/queue", responses=_COMMON_ERRORS)
def get_system_queue_endpoint(
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> dict[str, Any]:
    """Return durable local queue status, concurrency caps, and waiting/running jobs."""
    return service.get_system_queue()


@router.get("/api/system/settings", responses=_COMMON_ERRORS)
def get_system_settings_endpoint(
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> dict[str, Any]:
    """Return validated local execution settings and live-apply vs restart-required metadata."""
    return service.get_system_settings()


@router.patch("/api/system/settings", responses=_COMMON_ERRORS)
def update_system_settings_endpoint(
    payload: dict[str, Any],
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> dict[str, Any]:
    """Validate and apply local execution settings dynamically without weakening security controls."""
    return service.update_system_settings(payload)


@router.post("/api/system/maintenance/cleanup", responses=_COMMON_ERRORS)
def run_storage_maintenance_endpoint(
    service: JobManagementService = Depends(_get_job_service),  # noqa: B008
) -> dict[str, Any]:
    """Safely prune expired events/logs and abandoned temp files without touching active artifacts."""
    return service.run_storage_maintenance()
