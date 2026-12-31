"""SQLAlchemy repository for unified background jobs, attempts, dependencies, events & leases."""

from datetime import datetime
import json
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.database import DatabaseError
from app.jobs.models import ACTIVE_JOB_STATUSES, JobStatus
from app.jobs.state_machine import validate_retry_transition, validate_transition
from app.models.dataset import utc_now
from app.models.job import (
    BackgroundJob,
    JobAttempt,
    JobDependency,
    JobEvent,
    SchedulerLease,
)

DEFAULT_JOB_LIST_LIMIT = 20
MAX_JOB_LIST_LIMIT = 100
MAX_EVENTS_PER_JOB = 500


class SQLAlchemyJobRepository:
    """Service-owned transactional repository for Milestone 11 unified job tables."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_job(self, job: BackgroundJob) -> BackgroundJob:
        try:
            self._session.add(job)
            self._session.flush()
            return job
        except SQLAlchemyError as exc:
            raise DatabaseError("Failed to create background job record.") from exc

    def get_job(self, job_id: str) -> BackgroundJob | None:
        return self._session.get(BackgroundJob, job_id)

    def get_job_by_entity(self, job_type: str, entity_id: str) -> BackgroundJob | None:
        stmt = (
            select(BackgroundJob)
            .where(BackgroundJob.job_type == job_type, BackgroundJob.entity_id == entity_id)
            .order_by(BackgroundJob.created_at.desc(), BackgroundJob.id.desc())
            .limit(1)
        )
        return self._session.scalar(stmt)

    def get_job_by_idempotency_key(self, idempotency_key: str) -> BackgroundJob | None:
        stmt = select(BackgroundJob).where(BackgroundJob.idempotency_key == idempotency_key)
        return self._session.scalar(stmt)

    def update_job_fields(self, job: BackgroundJob, **fields: Any) -> BackgroundJob:
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = utc_now()
        self._session.flush()
        return job

    def transition_job_status(
        self,
        job: BackgroundJob,
        target_status: JobStatus | str,
        *,
        provided_token: str | None = None,
        require_ownership: bool = False,
        **extra_fields: Any,
    ) -> BackgroundJob:
        """Validate transition via state machine + fencing token and persist atomically."""
        nxt = validate_transition(
            job.status,
            target_status,
            job_type=job.job_type,
            expected_token=job.ownership_token,
            provided_token=provided_token,
            require_ownership=require_ownership,
        )
        extra_fields["status"] = nxt.value
        return self.update_job_fields(job, **extra_fields)

    def transition_job_for_retry_or_resume(
        self,
        job: BackgroundJob,
        *,
        is_resume: bool = False,
        reason: str | None = None,
    ) -> BackgroundJob:
        """Transition a terminal job back to QUEUED with cleared ownership for a fresh attempt."""
        nxt = validate_retry_transition(job.status, is_resume=is_resume)
        now = utc_now()
        return self.update_job_fields(
            job,
            status=nxt.value,
            queued_at=now,
            worker_id=None,
            worker_pid=None,
            process_start_ticks=None,
            ownership_token=None,
            cancel_requested=False,
            cancellation_reason=None,
            cancel_requested_at=None,
            blocked_reason=None,
            error_code=None,
            error_message=None,
            retry_reason=reason,
            completed_at=None,
            next_retry_at=None,
        )

    def list_jobs(
        self,
        *,
        job_type: str | None = None,
        status: str | None = None,
        dataset_id: str | None = None,
        experiment_id: str | None = None,
        priority: str | None = None,
        limit: int = DEFAULT_JOB_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[list[BackgroundJob], int]:
        bounded_limit = max(1, min(int(limit), MAX_JOB_LIST_LIMIT))
        bounded_offset = max(0, int(offset))

        filters = []
        if job_type:
            filters.append(BackgroundJob.job_type == job_type)
        if status:
            filters.append(BackgroundJob.status == status)
        if dataset_id:
            filters.append(BackgroundJob.dataset_id == dataset_id)
        if experiment_id:
            filters.append(BackgroundJob.experiment_id == experiment_id)
        if priority:
            filters.append(BackgroundJob.priority == priority)

        count_stmt = select(func.count()).select_from(BackgroundJob)
        list_stmt = select(BackgroundJob)
        for cond in filters:
            count_stmt = count_stmt.where(cond)
            list_stmt = list_stmt.where(cond)

        total = int(self._session.scalar(count_stmt) or 0)
        items = list(
            self._session.scalars(
                list_stmt.order_by(BackgroundJob.created_at.desc(), BackgroundJob.id.desc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
        )
        return items, total

    def list_by_statuses(self, statuses: tuple[str, ...]) -> list[BackgroundJob]:
        stmt = (
            select(BackgroundJob)
            .where(BackgroundJob.status.in_(statuses))
            .order_by(
                BackgroundJob.priority_weight.desc(),
                BackgroundJob.queued_at.asc(),
                BackgroundJob.created_at.asc(),
                BackgroundJob.id.asc(),
            )
        )
        return list(self._session.scalars(stmt).all())

    def list_active_jobs(self) -> list[BackgroundJob]:
        return self.list_by_statuses(tuple(s.value for s in ACTIVE_JOB_STATUSES))

    def count_by_status(self, status: str, *, job_type: str | None = None) -> int:
        stmt = select(func.count()).select_from(BackgroundJob).where(BackgroundJob.status == status)
        if job_type:
            stmt = stmt.where(BackgroundJob.job_type == job_type)
        return int(self._session.scalar(stmt) or 0)

    def count_queued_and_blocked(self) -> int:
        stmt = (
            select(func.count())
            .select_from(BackgroundJob)
            .where(BackgroundJob.status.in_(("pending", "queued", "blocked")))
        )
        return int(self._session.scalar(stmt) or 0)

    # --- Attempts ---
    def create_attempt(self, attempt: JobAttempt) -> JobAttempt:
        self._session.add(attempt)
        self._session.flush()
        return attempt

    def get_attempt(self, attempt_id: str) -> JobAttempt | None:
        return self._session.get(JobAttempt, attempt_id)

    def get_latest_attempt(self, job_id: str) -> JobAttempt | None:
        stmt = (
            select(JobAttempt)
            .where(JobAttempt.job_id == job_id)
            .order_by(JobAttempt.attempt_number.desc())
            .limit(1)
        )
        return self._session.scalar(stmt)

    def list_attempts(self, job_id: str) -> list[JobAttempt]:
        stmt = (
            select(JobAttempt)
            .where(JobAttempt.job_id == job_id)
            .order_by(JobAttempt.attempt_number.asc())
        )
        return list(self._session.scalars(stmt).all())

    def update_attempt_fields(self, attempt: JobAttempt, **fields: Any) -> JobAttempt:
        for key, value in fields.items():
            setattr(attempt, key, value)
        self._session.flush()
        return attempt

    # --- Dependencies ---
    def add_dependency(
        self,
        job_id: str,
        depends_on_job_id: str,
        *,
        required_statuses: tuple[str, ...] = ("completed", "partially_completed"),
    ) -> JobDependency:
        dep = JobDependency(
            job_id=job_id,
            depends_on_job_id=depends_on_job_id,
            required_statuses_json=json.dumps(list(required_statuses)),
        )
        self._session.add(dep)
        self._session.flush()
        return dep

    def list_dependencies(self, job_id: str) -> list[JobDependency]:
        stmt = select(JobDependency).where(JobDependency.job_id == job_id)
        return list(self._session.scalars(stmt).all())

    def list_dependents(self, parent_job_id: str) -> list[JobDependency]:
        stmt = select(JobDependency).where(JobDependency.depends_on_job_id == parent_job_id)
        return list(self._session.scalars(stmt).all())

    # --- Events ---
    def add_event(
        self,
        *,
        job_id: str,
        event_type: str,
        message: str,
        severity: str = "info",
        attempt_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> JobEvent:
        ev = JobEvent(
            job_id=job_id,
            attempt_id=attempt_id,
            event_type=event_type[:64],
            severity=severity if severity in {"debug", "info", "warning", "error"} else "info",
            message=message[:1000],
            details_json=json.dumps(details or {}, allow_nan=False),
        )
        self._session.add(ev)
        self._session.flush()
        return ev

    def list_events(
        self,
        job_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[JobEvent], int]:
        bounded_limit = max(1, min(int(limit), MAX_EVENTS_PER_JOB))
        bounded_offset = max(0, int(offset))
        total = int(
            self._session.scalar(
                select(func.count()).select_from(JobEvent).where(JobEvent.job_id == job_id)
            )
            or 0
        )
        items = list(
            self._session.scalars(
                select(JobEvent)
                .where(JobEvent.job_id == job_id)
                .order_by(JobEvent.created_at.asc(), JobEvent.id.asc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
        )
        return items, total

    def prune_old_events(self, cutoff: datetime) -> int:
        res = self._session.execute(delete(JobEvent).where(JobEvent.created_at < cutoff))
        self._session.flush()
        return int(res.rowcount or 0)

    # --- Scheduler Lease ---
    def get_lease(self, lease_name: str) -> SchedulerLease | None:
        return self._session.get(SchedulerLease, lease_name)

    def upsert_lease(self, lease: SchedulerLease) -> SchedulerLease:
        merged = self._session.merge(lease)
        self._session.flush()
        return merged

    def delete_lease(self, lease_name: str, *, scheduler_id: str) -> bool:
        existing = self.get_lease(lease_name)
        if existing is None or existing.scheduler_id != scheduler_id:
            return False
        self._session.delete(existing)
        self._session.flush()
        return True
