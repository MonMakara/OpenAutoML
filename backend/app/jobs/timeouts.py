"""Execution, queue-wait, per-trial, heartbeat & shutdown timeout enforcement (Step 12)."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import json
import logging

from app.core.database import DatabaseManager
from app.jobs.models import TERMINAL_JOB_STATUSES, JobStatus
from app.jobs.resources import ResourceManager
from app.jobs.state_machine import generate_ownership_token
from app.jobs.worker_manager import UnifiedWorkerManager
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)


class TimeoutType(StrEnum):
    QUEUE_WAIT = "queue_wait_timeout"
    EXECUTION = "execution_timeout"
    PER_TRIAL = "per_trial_timeout"
    HEARTBEAT = "heartbeat_timeout"
    GRACEFUL_SHUTDOWN = "graceful_shutdown_timeout"


@dataclass(frozen=True)
class TimeoutEnforcementRecord:
    job_id: str
    timeout_type: str
    reason: str
    worker_terminated: bool


class TimeoutEnforcer:
    """Actively enforces queue-wait and hard execution timeouts by stopping owned workers."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        worker_manager: UnifiedWorkerManager,
        resource_manager: ResourceManager | None = None,
        domain_timeout_hook: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self._db = db_manager
        self._workers = worker_manager
        self._resources = resource_manager
        self._domain_hook = domain_timeout_hook

    def enforce_timeouts(
        self, *, now: datetime | None = None, grace_seconds: float = 1.0
    ) -> list[TimeoutEnforcementRecord]:
        """Inspect queued and running jobs; stop timed-out workers and record TIMED_OUT status."""
        check_now = now or utc_now()
        enforced: list[TimeoutEnforcementRecord] = []

        # 1. Queue wait timeouts
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            for job in repo.list_by_statuses((JobStatus.QUEUED.value,)):
                cfg = json.loads(job.resource_config_json or "{}")
                q_limit = max(5, int(cfg.get("queue_timeout_seconds", 3600)))
                ref_ts = job.queued_at or job.created_at
                if ref_ts and (check_now - ref_ts).total_seconds() > q_limit:
                    reason = f"Job exceeded queue waiting timeout ({q_limit}s) before dispatch."
                    repo.transition_job_status(
                        job,
                        JobStatus.TIMED_OUT,
                        error_code=TimeoutType.QUEUE_WAIT.value.upper(),
                        error_message=reason,
                        current_stage="timed_out",
                        completed_at=check_now,
                    )
                    repo.add_event(
                        job_id=job.id,
                        event_type="job_timed_out",
                        severity="error",
                        message=reason,
                        details={"timeout_type": TimeoutType.QUEUE_WAIT.value},
                    )
                    enforced.append(
                        TimeoutEnforcementRecord(
                            job_id=job.id,
                            timeout_type=TimeoutType.QUEUE_WAIT.value,
                            reason=reason,
                            worker_terminated=False,
                        )
                    )

        # 2. Active execution timeouts
        timed_out_running: list[tuple[str, str, str, int]] = []
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            for job in repo.list_by_statuses((JobStatus.RUNNING.value,)):
                cfg = json.loads(job.resource_config_json or "{}")
                exec_limit = max(5, int(cfg.get("timeout_seconds", 1800)))
                ref_ts = job.started_at or job.created_at
                if ref_ts and (check_now - ref_ts).total_seconds() > exec_limit:
                    timed_out_running.append((job.id, job.job_type, job.entity_id, exec_limit))

        for job_id, job_type, entity_id, exec_limit in timed_out_running:
            reason = f"Job exceeded execution timeout budget ({exec_limit}s); worker terminated."
            # Fence off the dying worker so its exit callback cannot overwrite TIMED_OUT with FAILED.
            with self._db.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                job = repo.get_job(job_id)
                if job is None or JobStatus(job.status) in TERMINAL_JOB_STATUSES:
                    continue
                repo.update_job_fields(job, ownership_token=generate_ownership_token())

            terminated = self._workers.terminate_worker(job_id, grace_seconds=grace_seconds)
            if self._resources is not None:
                self._resources.release(job_id)

            with self._db.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                job = repo.get_job(job_id)
                if job is None or JobStatus(job.status) in TERMINAL_JOB_STATUSES:
                    continue
                elapsed = (
                    round((check_now - job.started_at).total_seconds(), 4)
                    if job.started_at
                    else None
                )
                repo.transition_job_status(
                    job,
                    JobStatus.TIMED_OUT,
                    error_code=TimeoutType.EXECUTION.value.upper(),
                    error_message=reason,
                    current_stage="timed_out",
                    completed_at=check_now,
                    duration_seconds=elapsed,
                )
                latest = repo.get_latest_attempt(job_id)
                if latest is not None and JobStatus(latest.status) not in TERMINAL_JOB_STATUSES:
                    repo.update_attempt_fields(
                        latest,
                        status=JobStatus.TIMED_OUT.value,
                        completed_at=check_now,
                        error_code=TimeoutType.EXECUTION.value.upper(),
                        error_message=reason,
                        duration_seconds=elapsed,
                    )
                repo.add_event(
                    job_id=job_id,
                    attempt_id=latest.id if latest else None,
                    event_type="job_timed_out",
                    severity="error",
                    message=reason,
                    details={
                        "timeout_type": TimeoutType.EXECUTION.value,
                        "worker_terminated": terminated,
                    },
                )

            if self._domain_hook is not None:
                try:
                    self._domain_hook(job_type, entity_id, reason)
                except Exception:  # noqa: BLE001
                    logger.exception("Domain timeout hook failed for job %s", job_id)

            enforced.append(
                TimeoutEnforcementRecord(
                    job_id=job_id,
                    timeout_type=TimeoutType.EXECUTION.value,
                    reason=reason,
                    worker_terminated=terminated,
                )
            )

        return enforced
