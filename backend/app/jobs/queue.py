"""Durable SQLite-backed local job queue with atomic claiming & single-scheduler lease."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
import json
import os
from typing import Any
from uuid import uuid4

from sqlalchemy import text, update

from app.core.database import DatabaseManager
from app.jobs.exceptions import (
    JobNotFoundError,
    JobQueueFullError,
    JobStateTransitionError,
    SchedulerLeaseError,
)
from app.jobs.models import (
    PRIORITY_WEIGHTS,
    JobPriority,
    JobStatus,
    JobSubmissionSpec,
)
from app.jobs.state_machine import generate_ownership_token
from app.models.dataset import utc_now
from app.models.job import BackgroundJob, JobAttempt, SchedulerLease
from app.repositories.job_repository import SQLAlchemyJobRepository

DEFAULT_MAX_QUEUED_JOBS = 100
DEFAULT_LEASE_NAME = "openautoml_primary_scheduler"
DEFAULT_LEASE_TTL_SECONDS = 30


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@dataclass(frozen=True)
class ClaimedJob:
    """Immutable claim ticket returned atomically to the scheduler/worker manager."""

    job_id: str
    attempt_id: str
    attempt_number: int
    job_type: str
    entity_id: str
    display_name: str
    ownership_token: str
    worker_id: str
    request_config: dict[str, Any]
    resource_config: dict[str, Any]


def _begin_immediate_if_sqlite(session: Any) -> None:
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        session.execute(text("BEGIN IMMEDIATE"))


class PersistentJobQueue:
    """SQLite-backed durable local job queue (zero in-memory-only queue state, zero Redis)."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        max_queued_jobs: int = DEFAULT_MAX_QUEUED_JOBS,
        lease_name: str = DEFAULT_LEASE_NAME,
    ) -> None:
        self._db = db_manager
        self._max_queued = max(1, int(max_queued_jobs))
        self._lease_name = lease_name

    @property
    def max_queued_jobs(self) -> int:
        return self._max_queued

    def set_max_queued_jobs(self, limit: int) -> None:
        self._max_queued = max(1, int(limit))

    # --- Single-Scheduler Lease Enforcement ---
    def acquire_scheduler_lease(
        self,
        scheduler_id: str,
        *,
        ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        host_pid: int | None = None,
    ) -> SchedulerLease:
        """Atomically acquire or renew the exclusive local scheduler lease."""
        pid = int(host_pid if host_pid is not None else os.getpid())
        now = utc_now()
        expires = now + timedelta(seconds=max(5, int(ttl_seconds)))

        with self._db.session_scope() as session:
            _begin_immediate_if_sqlite(session)
            repo = SQLAlchemyJobRepository(session)
            existing = repo.get_lease(self._lease_name)
            if existing is not None and existing.scheduler_id != scheduler_id:
                still_valid = existing.expires_at > now and _pid_alive(existing.host_pid)
                if still_valid:
                    raise SchedulerLeaseError(
                        f"Scheduler lease '{self._lease_name}' is actively held by "
                        f"'{existing.scheduler_id}' (pid={existing.host_pid}). "
                        "OpenAutoML enforces single-scheduler local execution."
                    )
            lease = SchedulerLease(
                lease_name=self._lease_name,
                scheduler_id=scheduler_id,
                host_pid=pid,
                acquired_at=(
                    existing.acquired_at
                    if existing is not None and existing.scheduler_id == scheduler_id
                    else now
                ),
                heartbeat_at=now,
                expires_at=expires,
            )
            return repo.upsert_lease(lease)

    def release_scheduler_lease(self, scheduler_id: str) -> bool:
        with self._db.session_scope() as session:
            return SQLAlchemyJobRepository(session).delete_lease(
                self._lease_name, scheduler_id=scheduler_id
            )

    # --- Durable Submission ---
    def enqueue(
        self,
        spec: JobSubmissionSpec,
        *,
        resume_capability: str = "none",
        initial_stage: str = "queued",
    ) -> tuple[str, bool]:
        """Persist and enqueue a job; returns `(job_id, deduplicated_existing)`."""
        now = utc_now()
        with self._db.session_scope() as session:
            _begin_immediate_if_sqlite(session)
            repo = SQLAlchemyJobRepository(session)

            if spec.idempotency_key:
                existing = repo.get_job_by_idempotency_key(spec.idempotency_key)
                if existing is not None:
                    return existing.id, True

            current_queued = repo.count_queued_and_blocked()
            if current_queued >= self._max_queued:
                raise JobQueueFullError(
                    f"Job queue capacity reached ({current_queued}/{self._max_queued} pending/"
                    "queued/blocked jobs). Wait for queued jobs to finish or cancel unused jobs."
                )

            # Check prerequisite dependencies
            unmet_deps: list[str] = []
            for dep_id in spec.dependency_job_ids:
                parent = repo.get_job(dep_id)
                if parent is None:
                    raise JobNotFoundError(f"Prerequisite dependency job '{dep_id}' not found.")
                if parent.status not in {
                    JobStatus.COMPLETED.value,
                    JobStatus.PARTIALLY_COMPLETED.value,
                }:
                    unmet_deps.append(f"{dep_id} ({parent.status})")

            initial_status = JobStatus.BLOCKED if unmet_deps else JobStatus.QUEUED
            blocked_reason = (
                f"Waiting on prerequisite job(s): {', '.join(unmet_deps)}" if unmet_deps else None
            )

            job_id = str(uuid4())
            job = BackgroundJob(
                id=job_id,
                job_type=spec.job_type.value,
                display_name=spec.display_name,
                entity_id=spec.entity_id,
                dataset_id=spec.dataset_id,
                experiment_id=spec.experiment_id,
                priority=spec.priority.value,
                priority_weight=PRIORITY_WEIGHTS[spec.priority],
                status=initial_status.value,
                current_stage="blocked" if unmet_deps else initial_stage,
                attempt_number=0,
                max_retries=spec.resource_spec.max_retries,
                idempotency_key=spec.idempotency_key,
                blocked_reason=blocked_reason,
                resume_capability=resume_capability,
                request_config_json=json.dumps(spec.request_config, allow_nan=False),
                resource_config_json=json.dumps(
                    spec.resource_spec.model_dump(mode="json"), allow_nan=False
                ),
                created_at=now,
                queued_at=None if unmet_deps else now,
            )
            repo.create_job(job)

            for dep_id in spec.dependency_job_ids:
                repo.add_dependency(job_id, dep_id)

            repo.add_event(
                job_id=job_id,
                event_type="job_submitted",
                message=f"Submitted {spec.job_type.value} job '{spec.display_name}' "
                f"(priority={spec.priority.value}).",
            )
            if unmet_deps:
                repo.add_event(
                    job_id=job_id,
                    event_type="job_blocked",
                    message=blocked_reason or "Blocked on prerequisite dependencies.",
                )
            else:
                repo.add_event(
                    job_id=job_id,
                    event_type="job_queued",
                    message="Job placed in durable local execution queue.",
                )
            return job_id, False

    def cancel_queued(self, job_id: str, *, reason: str = "Cancelled before execution.") -> str:
        """Atomically cancel a PENDING, QUEUED, or BLOCKED job before a worker claims it."""
        now = utc_now()
        with self._db.session_scope() as session:
            _begin_immediate_if_sqlite(session)
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")
            if job.status not in {
                JobStatus.PENDING.value,
                JobStatus.QUEUED.value,
                JobStatus.BLOCKED.value,
            }:
                raise JobStateTransitionError(
                    f"Job '{job_id}' is in '{job.status}' status and cannot be pre-execution cancelled."
                )
            repo.transition_job_status(
                job,
                JobStatus.CANCELLED,
                cancel_requested=True,
                cancellation_reason=reason,
                cancel_requested_at=now,
                completed_at=now,
                current_stage="cancelled",
            )
            repo.add_event(
                job_id=job_id,
                event_type="job_cancelled",
                severity="warning",
                message=reason,
            )
            return JobStatus.CANCELLED.value

    def list_queued(self) -> list[BackgroundJob]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            jobs = repo.list_by_statuses((JobStatus.QUEUED.value,))
            for j in jobs:
                session.expunge(j)
            return jobs

    def claim_next_eligible(
        self,
        *,
        worker_id: str,
        allowed_job_types: set[str] | None = None,
        ranker: Callable[[list[BackgroundJob]], list[BackgroundJob]] | None = None,
        eligibility_check: Callable[[BackgroundJob], bool] | None = None,
    ) -> ClaimedJob | None:
        """Atomically claim the highest-priority eligible queued job (zero duplicate claims)."""
        now = utc_now()
        with self._db.session_scope() as session:
            _begin_immediate_if_sqlite(session)
            repo = SQLAlchemyJobRepository(session)
            candidates = repo.list_by_statuses((JobStatus.QUEUED.value,))
            if not candidates:
                return None

            ordered = ranker(candidates) if ranker is not None else candidates
            chosen: BackgroundJob | None = None
            for job in ordered:
                if allowed_job_types is not None and job.job_type not in allowed_job_types:
                    continue
                if job.next_retry_at is not None and job.next_retry_at > now:
                    continue
                if eligibility_check is not None and not eligibility_check(job):
                    continue
                chosen = job
                break

            if chosen is None:
                return None

            token = generate_ownership_token()
            next_attempt = int(chosen.attempt_number) + 1

            # Conditional compare-and-swap update prevents double claiming even across processes.
            stmt = (
                update(BackgroundJob)
                .where(
                    BackgroundJob.id == chosen.id,
                    BackgroundJob.status == JobStatus.QUEUED.value,
                    BackgroundJob.attempt_number == chosen.attempt_number,
                )
                .values(
                    status=JobStatus.RUNNING.value,
                    current_stage="starting",
                    attempt_number=next_attempt,
                    worker_id=worker_id,
                    ownership_token=token,
                    started_at=now,
                    last_heartbeat_at=now,
                    updated_at=now,
                )
            )
            res = session.execute(stmt)
            if int(res.rowcount or 0) != 1:
                return None

            attempt_id = str(uuid4())
            repo.create_attempt(
                JobAttempt(
                    id=attempt_id,
                    job_id=chosen.id,
                    attempt_number=next_attempt,
                    status=JobStatus.RUNNING.value,
                    worker_id=worker_id,
                    ownership_token=token,
                    started_at=now,
                    last_heartbeat_at=now,
                )
            )
            repo.add_event(
                job_id=chosen.id,
                attempt_id=attempt_id,
                event_type="job_claimed",
                message=f"Claimed attempt #{next_attempt} by worker '{worker_id}'.",
            )
            return ClaimedJob(
                job_id=chosen.id,
                attempt_id=attempt_id,
                attempt_number=next_attempt,
                job_type=chosen.job_type,
                entity_id=chosen.entity_id,
                display_name=chosen.display_name,
                ownership_token=token,
                worker_id=worker_id,
                request_config=json.loads(chosen.request_config_json or "{}"),
                resource_config=json.loads(chosen.resource_config_json or "{}"),
            )

    def get_queue_snapshot(self) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            queued = repo.list_by_statuses((JobStatus.QUEUED.value,))
            blocked = repo.list_by_statuses((JobStatus.BLOCKED.value,))
            running = repo.list_by_statuses((JobStatus.RUNNING.value, JobStatus.CANCELLING.value))
            lease = repo.get_lease(self._lease_name)
            return {
                "max_queued_jobs": self._max_queued,
                "queued_count": len(queued),
                "blocked_count": len(blocked),
                "running_count": len(running),
                "queued_jobs": [
                    {
                        "id": j.id,
                        "job_type": j.job_type,
                        "display_name": j.display_name,
                        "priority": j.priority,
                        "queued_at": j.queued_at.isoformat() if j.queued_at else None,
                    }
                    for j in queued
                ],
                "blocked_jobs": [
                    {
                        "id": j.id,
                        "job_type": j.job_type,
                        "display_name": j.display_name,
                        "blocked_reason": j.blocked_reason,
                    }
                    for j in blocked
                ],
                "scheduler_lease": (
                    {
                        "lease_name": lease.lease_name,
                        "scheduler_id": lease.scheduler_id,
                        "host_pid": lease.host_pid,
                        "expires_at": lease.expires_at.isoformat(),
                    }
                    if lease is not None
                    else None
                ),
            }


def default_priority_for_job_type(job_type: str) -> JobPriority:
    """Return sensible default priority (fast diagnostics/refits default to normal)."""
    if job_type in {"evaluation", "refit"}:
        return JobPriority.NORMAL
    return JobPriority.NORMAL
