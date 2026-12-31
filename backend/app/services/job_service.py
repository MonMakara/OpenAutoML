"""Application service exposing UnifiedJobRuntime for Job Management & System Telemetry APIs."""

import json
import re
import time
from typing import Any

from app.core.database import DatabaseManager
from app.jobs.exceptions import (
    JobConfigurationError,
    JobDependencyError,
    JobNotFoundError,
    JobRetryError,
    JobStateTransitionError,
)
from app.jobs.models import JobAttemptView, JobStatus, JobSummaryView, JobType
from app.jobs.resume import evaluate_resume_eligibility
from app.models.evaluation import ModelEvaluation
from app.models.job import BackgroundJob, JobAttempt
from app.repositories.job_repository import SQLAlchemyJobRepository
from app.schemas.job import (
    JobActionResponse,
    JobAttemptsResponse,
    JobDetailResponse,
    JobEventsResponse,
    JobListResponse,
    JobLogsResponse,
    JobStatusResponse,
)
from app.services.exceptions import ServiceError
from app.services.unified_job_runtime import UnifiedJobRuntime

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_job_id(job_id: str) -> str:
    cleaned = str(job_id).strip()
    if not _SAFE_JOB_ID_RE.match(cleaned):
        raise ServiceError("Invalid job identifier format.", code="INVALID_JOB_ID", status_code=400)
    return cleaned


def _related_route(job: BackgroundJob) -> str | None:
    if job.job_type in (JobType.TRAINING.value, JobType.REFIT.value):
        if job.experiment_id:
            return f"#/experiments/{job.experiment_id}/training"
        return "#/training"
    if job.job_type == JobType.OPTIMIZATION.value:
        if job.experiment_id:
            return f"#/experiments/{job.experiment_id}/optimization"
        return "#/optimization"
    if job.job_type in (JobType.EVALUATION.value, JobType.REPORT_GENERATION.value):
        return "#/evaluations"
    if job.job_type == JobType.EXPLAINABILITY.value:
        return "#/explainability"
    return None


def _attempt_to_view(att: JobAttempt) -> JobAttemptView:
    return JobAttemptView(
        id=att.id,
        job_id=att.job_id,
        attempt_number=att.attempt_number,
        status=att.status,
        worker_id=att.worker_id,
        worker_pid=att.worker_pid,
        process_start_ticks=att.process_start_ticks,
        exit_code=att.exit_code,
        error_code=att.error_code,
        error_message=att.error_message,
        log_storage_key=None,  # Never expose internal storage keys in API responses
        started_at=att.started_at,
        last_heartbeat_at=att.last_heartbeat_at,
        completed_at=att.completed_at,
        duration_seconds=att.duration_seconds,
    )


class JobManagementService:
    """Facade bridging FastAPI routes with UnifiedJobRuntime and SQLAlchemyJobRepository."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        runtime: UnifiedJobRuntime,
    ) -> None:
        self._db = db_manager
        self._runtime = runtime

    def _job_to_summary(
        self,
        job: BackgroundJob,
        *,
        eval_record: ModelEvaluation | None = None,
    ) -> JobSummaryView:
        retry_dec = self._runtime.retry_engine.evaluate_retry_eligibility(
            job, manual=True, evaluation_record=eval_record
        )
        return JobSummaryView(
            id=job.id,
            job_type=job.job_type,
            display_name=job.display_name,
            entity_id=job.entity_id,
            dataset_id=job.dataset_id,
            experiment_id=job.experiment_id,
            priority=job.priority,
            status=job.status,
            current_stage=job.current_stage,
            progress_current=job.progress_current,
            progress_total=job.progress_total,
            attempt_number=job.attempt_number,
            max_retries=job.max_retries,
            worker_id=job.worker_id,
            worker_pid=job.worker_pid,
            cancel_requested=bool(job.cancel_requested),
            cancellation_reason=job.cancellation_reason,
            blocked_reason=job.blocked_reason,
            error_code=job.error_code,
            error_message=job.error_message,
            retry_eligible=retry_dec.eligible,
            resume_capability=job.resume_capability,
            resource_config=json.loads(job.resource_config_json)
            if job.resource_config_json
            else {},
            created_at=job.created_at,
            queued_at=job.queued_at,
            started_at=job.started_at,
            last_heartbeat_at=job.last_heartbeat_at,
            cancel_requested_at=job.cancel_requested_at,
            completed_at=job.completed_at,
            duration_seconds=job.duration_seconds,
        )

    def list_jobs(
        self,
        *,
        job_type: str | None = None,
        status: str | None = None,
        dataset_id: str | None = None,
        experiment_id: str | None = None,
        priority: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> JobListResponse:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            rows, total = repo.list_jobs(
                job_type=job_type,
                status=status,
                dataset_id=dataset_id,
                experiment_id=experiment_id,
                priority=priority,
                limit=limit,
                offset=offset,
            )
            items = []
            for row in rows:
                eval_rec = (
                    session.get(ModelEvaluation, row.entity_id)
                    if row.job_type == JobType.EVALUATION.value
                    else None
                )
                items.append(self._job_to_summary(row, eval_record=eval_rec))
            counts = {st.value: repo.count_by_status(st.value) for st in JobStatus}
            return JobListResponse(
                items=items,
                total=total,
                limit=max(1, min(int(limit), 100)),
                offset=max(0, int(offset)),
                counts_by_status=counts,
            )

    def get_job_detail(self, job_id: str) -> JobDetailResponse:
        clean_id = _validate_job_id(job_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(clean_id)
            if job is None:
                raise ServiceError(
                    f"Job '{clean_id}' not found.", code="JOB_NOT_FOUND", status_code=404
                )
            eval_rec = (
                session.get(ModelEvaluation, job.entity_id)
                if job.job_type == JobType.EVALUATION.value
                else None
            )
            summary = self._job_to_summary(job, eval_record=eval_rec)
            attempts = [_attempt_to_view(a) for a in repo.list_attempts(clean_id)]
            retry_dec = self._runtime.retry_engine.evaluate_retry_eligibility(
                job, manual=True, evaluation_record=eval_rec
            )
            resume_elig = evaluate_resume_eligibility(
                job_type=job.job_type,
                status=job.status,
                is_immutable=bool(eval_rec.is_immutable) if eval_rec is not None else False,
            )
            req_cfg = json.loads(job.request_config_json) if job.request_config_json else {}
            exec_summary = (
                json.loads(job.execution_summary_json) if job.execution_summary_json else None
            )
            route = _related_route(job)

        deps = self._runtime.dependencies.get_dependency_summary(clean_id)
        return JobDetailResponse(
            job=summary,
            attempts=attempts,
            dependencies=deps,
            request_config=req_cfg,
            execution_summary=exec_summary,
            resume_eligibility=resume_elig,
            retry_eligibility={
                "eligible": retry_dec.eligible,
                "auto_retry_allowed": retry_dec.auto_retry_allowed,
                "category": retry_dec.category,
                "backoff_seconds": retry_dec.backoff_seconds,
                "reason": retry_dec.reason,
            },
            related_route=route,
        )

    def get_job_status(self, job_id: str) -> JobStatusResponse:
        clean_id = _validate_job_id(job_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(clean_id)
            if job is None:
                raise ServiceError(
                    f"Job '{clean_id}' not found.", code="JOB_NOT_FOUND", status_code=404
                )
            snap = {
                "id": job.id,
                "job_type": job.job_type,
                "display_name": job.display_name,
                "entity_id": job.entity_id,
                "status": job.status,
                "current_stage": job.current_stage,
                "progress_current": job.progress_current,
                "progress_total": job.progress_total,
                "attempt_number": job.attempt_number,
                "cancel_requested": bool(job.cancel_requested),
                "cancellation_reason": job.cancellation_reason,
                "blocked_reason": job.blocked_reason,
                "error_code": job.error_code,
                "error_message": job.error_message,
                "last_heartbeat_at": job.last_heartbeat_at,
                "duration_seconds": job.duration_seconds,
            }
        liveness = self._runtime.heartbeat.inspect_liveness(clean_id)
        return JobStatusResponse(
            **snap,
            liveness={
                "state": liveness.liveness,
                "worker_pid": liveness.worker_pid,
                "process_verified_alive": liveness.process_verified_alive,
                "heartbeat_age_seconds": liveness.heartbeat_age_seconds,
                "heartbeat_timeout_seconds": liveness.heartbeat_timeout_seconds,
                "safe_to_recover": liveness.safe_to_recover,
            },
        )

    def get_job_events(self, job_id: str, *, limit: int = 50, offset: int = 0) -> JobEventsResponse:
        clean_id = _validate_job_id(job_id)
        try:
            items, total = self._runtime.observability.get_events(
                clean_id, limit=limit, offset=offset
            )
        except JobNotFoundError as exc:
            raise ServiceError(str(exc), code="JOB_NOT_FOUND", status_code=404) from exc
        return JobEventsResponse(
            job_id=clean_id,
            items=items,
            total=total,
            limit=max(1, min(int(limit), 500)),
            offset=max(0, int(offset)),
        )

    def get_job_logs(
        self,
        job_id: str,
        *,
        attempt_number: int | None = None,
        max_bytes: int = 32_768,
    ) -> JobLogsResponse:
        clean_id = _validate_job_id(job_id)
        try:
            data = self._runtime.observability.get_logs(
                clean_id, attempt_number=attempt_number, max_bytes=max_bytes
            )
        except JobNotFoundError as exc:
            raise ServiceError(str(exc), code="JOB_NOT_FOUND", status_code=404) from exc
        return JobLogsResponse(**data)

    def get_job_attempts(self, job_id: str) -> JobAttemptsResponse:
        clean_id = _validate_job_id(job_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            if repo.get_job(clean_id) is None:
                raise ServiceError(
                    f"Job '{clean_id}' not found.", code="JOB_NOT_FOUND", status_code=404
                )
            items = [_attempt_to_view(a) for a in repo.list_attempts(clean_id)]
        return JobAttemptsResponse(job_id=clean_id, items=items)

    def cancel_job(self, job_id: str, *, reason: str | None = None) -> JobActionResponse:
        clean_id = _validate_job_id(job_id)
        try:
            outcome = self._runtime.cancel_job(
                clean_id, reason=reason or "Cancellation requested via Job Management API."
            )
        except JobNotFoundError as exc:
            raise ServiceError(str(exc), code="JOB_NOT_FOUND", status_code=404) from exc
        except (JobStateTransitionError, JobConfigurationError) as exc:
            raise ServiceError(str(exc), code="JOB_ACTION_REJECTED", status_code=409) from exc
        return JobActionResponse(
            job_id=clean_id,
            action="cancel",
            status=outcome.status,
            message=outcome.message,
            details={"cancel_requested": outcome.cancel_requested, "reason": outcome.reason},
        )

    def retry_job(self, job_id: str, *, reason: str | None = None) -> JobActionResponse:
        clean_id = _validate_job_id(job_id)
        try:
            _, decision = self._runtime.retry_job(
                clean_id, reason=reason or "Manual retry requested via Job Management API."
            )
        except JobNotFoundError as exc:
            raise ServiceError(str(exc), code="JOB_NOT_FOUND", status_code=404) from exc
        except (JobRetryError, JobStateTransitionError, JobDependencyError) as exc:
            raise ServiceError(str(exc), code="JOB_RETRY_REJECTED", status_code=409) from exc
        return JobActionResponse(
            job_id=clean_id,
            action="retry",
            status=JobStatus.QUEUED.value,
            message="Job queued for retry.",
            details={"category": decision.category, "reason": decision.reason},
        )

    def resume_job(self, job_id: str, *, reason: str | None = None) -> JobActionResponse:
        clean_id = _validate_job_id(job_id)
        try:
            info = self._runtime.resume_job(
                clean_id, reason=reason or "Manual resume requested via Job Management API."
            )
        except JobNotFoundError as exc:
            raise ServiceError(str(exc), code="JOB_NOT_FOUND", status_code=404) from exc
        except (JobRetryError, JobStateTransitionError, JobDependencyError) as exc:
            raise ServiceError(str(exc), code="JOB_RESUME_REJECTED", status_code=409) from exc
        return JobActionResponse(
            job_id=clean_id,
            action="resume",
            status=JobStatus.QUEUED.value,
            message="Job queued for resume.",
            details=info,
        )

    def get_system_resources(self) -> dict[str, Any]:
        handles = self._runtime.worker_manager.get_active_handles()
        now_m = time.monotonic()
        active_workers = [
            {
                "worker_id": h.worker_id,
                "job_id": h.job_id,
                "job_type": h.job_type,
                "pid": h.pid,
                "elapsed_seconds": round(max(0.0, now_m - h.started_monotonic), 2),
            }
            for h in handles
        ]
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            active_jobs = repo.count_by_status(JobStatus.RUNNING.value) + repo.count_by_status(
                JobStatus.CANCELLING.value
            )
            queued_jobs = repo.count_queued_and_blocked()

        return self._runtime.telemetry.collect(
            active_workers=active_workers,
            active_job_count=active_jobs,
            queued_job_count=queued_jobs,
            resource_limits=self._runtime.resource_manager.snapshot(),
        )

    def get_system_workers(self) -> dict[str, Any]:
        resources = self.get_system_resources()
        return {
            "timestamp": resources["timestamp"],
            "active_worker_count": len(resources["worker_processes"]),
            "workers": resources["worker_processes"],
            "scheduler": self._runtime.scheduler.get_scheduler_status(),
        }

    def get_system_queue(self) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            queued = repo.list_by_statuses((JobStatus.QUEUED.value, JobStatus.BLOCKED.value))
            running = repo.list_by_statuses((JobStatus.RUNNING.value, JobStatus.CANCELLING.value))
            return {
                "scheduler": self._runtime.scheduler.get_scheduler_status(),
                "max_queued_jobs": self._runtime.queue.max_queued_jobs,
                "queued_count": sum(1 for j in queued if j.status == JobStatus.QUEUED.value),
                "blocked_count": sum(1 for j in queued if j.status == JobStatus.BLOCKED.value),
                "running_count": len(running),
                "queued_jobs": [
                    {
                        "id": j.id,
                        "job_type": j.job_type,
                        "display_name": j.display_name,
                        "status": j.status,
                        "priority": j.priority,
                        "blocked_reason": j.blocked_reason,
                        "queued_at": j.queued_at.isoformat() if j.queued_at else None,
                    }
                    for j in queued[:50]
                ],
                "running_jobs": [
                    {
                        "id": j.id,
                        "job_type": j.job_type,
                        "display_name": j.display_name,
                        "status": j.status,
                        "worker_id": j.worker_id,
                        "worker_pid": j.worker_pid,
                        "started_at": j.started_at.isoformat() if j.started_at else None,
                    }
                    for j in running
                ],
            }

    def get_system_settings(self) -> dict[str, Any]:
        return self._runtime.settings_manager.get_payload()

    def update_system_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        try:
            self._runtime.settings_manager.update(patch)
        except JobConfigurationError as exc:
            raise ServiceError(
                str(exc), code="INVALID_EXECUTION_SETTINGS", status_code=422
            ) from exc
        return self._runtime.settings_manager.get_payload()

    def run_storage_maintenance(self, *, temp_file_max_age_seconds: int = 3600) -> dict[str, Any]:
        report = self._runtime.run_storage_maintenance(
            temp_file_max_age_seconds=temp_file_max_age_seconds
        )
        return report.to_dict()
