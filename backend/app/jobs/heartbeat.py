"""Worker heartbeat tracking, ownership fencing, and liveness verification (Step 10 / AML-110)."""

from dataclasses import dataclass
from datetime import datetime
import json
from typing import Any

from app.core.database import DatabaseManager
from app.jobs.exceptions import JobNotFoundError, JobOwnershipError, JobStateTransitionError
from app.jobs.models import TERMINAL_JOB_STATUSES, JobStatus
from app.jobs.state_machine import verify_ownership_token
from app.jobs.worker_manager import verify_owned_process
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository


@dataclass(frozen=True)
class WorkerLivenessReport:
    """Explicit liveness assessment distinguishing stale heartbeats from dead OS processes."""

    job_id: str
    attempt_number: int
    status: str
    liveness: str  # "healthy" | "heartbeat_stale_process_alive" | "process_dead" | "not_running"
    worker_pid: int | None
    process_verified_alive: bool
    heartbeat_age_seconds: float | None
    heartbeat_timeout_seconds: int
    safe_to_recover: bool


class HeartbeatOwnershipService:
    """Enforces fencing-token ownership for worker heartbeats, progress, and completion writes."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def register_worker_process(
        self,
        *,
        job_id: str,
        attempt_id: str,
        ownership_token: str,
        worker_pid: int,
        process_start_ticks: int | None,
    ) -> None:
        now = utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            verify_ownership_token(
                expected_token=job.ownership_token, provided_token=ownership_token
            )
            repo.update_job_fields(
                job,
                worker_pid=int(worker_pid),
                process_start_ticks=process_start_ticks,
                last_heartbeat_at=now,
            )
            att = repo.get_attempt(attempt_id)
            if att is not None:
                repo.update_attempt_fields(
                    att,
                    worker_pid=int(worker_pid),
                    process_start_ticks=process_start_ticks,
                    last_heartbeat_at=now,
                )
            repo.add_event(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type="worker_started",
                message=f"Worker registered (pid={worker_pid}, attempt=#{job.attempt_number}).",
            )

    def record_heartbeat(
        self,
        *,
        job_id: str,
        ownership_token: str,
        current_stage: str | None = None,
        progress_current: int | None = None,
        progress_total: int | None = None,
    ) -> datetime:
        """Update last_heartbeat_at & measurable progress strictly for the active owning worker."""
        now = utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            if JobStatus(job.status) in TERMINAL_JOB_STATUSES:
                raise JobStateTransitionError(
                    f"Cannot heartbeat terminal job '{job_id}' (status={job.status})."
                )
            verify_ownership_token(
                expected_token=job.ownership_token, provided_token=ownership_token
            )
            fields: dict[str, Any] = {"last_heartbeat_at": now}
            if current_stage is not None:
                fields["current_stage"] = current_stage[:64]
            if progress_current is not None:
                fields["progress_current"] = int(progress_current)
            if progress_total is not None:
                fields["progress_total"] = int(progress_total)
            repo.update_job_fields(job, **fields)

            latest = repo.get_latest_attempt(job_id)
            if latest is not None and latest.ownership_token == ownership_token:
                repo.update_attempt_fields(latest, last_heartbeat_at=now)
        return now

    def finalize_attempt_with_ownership(
        self,
        *,
        job_id: str,
        attempt_id: str,
        ownership_token: str,
        target_status: JobStatus | str,
        exit_code: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        log_storage_key: str | None = None,
        duration_seconds: float | None = None,
        execution_summary: dict[str, Any] | None = None,
    ) -> JobStatus:
        """Atomically finalize job + attempt strictly if ownership_token still owns the job."""
        now = utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")
            verify_ownership_token(
                expected_token=job.ownership_token, provided_token=ownership_token
            )

            extra: dict[str, Any] = {
                "completed_at": now,
                "last_heartbeat_at": now,
                "current_stage": JobStatus(str(target_status)).value,
            }
            if duration_seconds is not None:
                extra["duration_seconds"] = round(max(0.0, float(duration_seconds)), 4)
            if error_code is not None:
                extra["error_code"] = error_code[:64]
            if error_message is not None:
                extra["error_message"] = error_message[:1000]
            if execution_summary is not None:
                extra["execution_summary_json"] = json.dumps(execution_summary, allow_nan=False)

            repo.transition_job_status(
                job,
                target_status,
                provided_token=ownership_token,
                require_ownership=True,
                **extra,
            )

            att = repo.get_attempt(attempt_id)
            if att is not None:
                att_fields: dict[str, Any] = {
                    "status": job.status,
                    "completed_at": now,
                    "last_heartbeat_at": now,
                }
                if exit_code is not None:
                    att_fields["exit_code"] = int(exit_code)
                if error_code is not None:
                    att_fields["error_code"] = error_code[:64]
                if error_message is not None:
                    att_fields["error_message"] = error_message[:1000]
                if log_storage_key is not None:
                    att_fields["log_storage_key"] = log_storage_key
                if duration_seconds is not None:
                    att_fields["duration_seconds"] = round(max(0.0, float(duration_seconds)), 4)
                repo.update_attempt_fields(att, **att_fields)

            sev = "info" if job.status in {"completed", "partially_completed"} else "error"
            if job.status == "cancelled":
                sev = "warning"
            repo.add_event(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type=f"job_{job.status}",
                severity=sev,
                message=error_message or f"Job transitioned to '{job.status}'.",
                details={"exit_code": exit_code, "attempt_number": job.attempt_number},
            )
            return JobStatus(job.status)

    def inspect_liveness(self, job_id: str, *, now: datetime | None = None) -> WorkerLivenessReport:
        """Check both heartbeat age AND actual OS process existence (never assume dead blindly)."""
        check_now = now or utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' not found.")

            cfg = json.loads(job.resource_config_json or "{}")
            hb_timeout = max(5, int(cfg.get("heartbeat_timeout_seconds", 90)))

            if job.status not in {JobStatus.RUNNING.value, JobStatus.CANCELLING.value}:
                return WorkerLivenessReport(
                    job_id=job.id,
                    attempt_number=job.attempt_number,
                    status=job.status,
                    liveness="not_running",
                    worker_pid=job.worker_pid,
                    process_verified_alive=False,
                    heartbeat_age_seconds=None,
                    heartbeat_timeout_seconds=hb_timeout,
                    safe_to_recover=False,
                )

            ref_ts = job.last_heartbeat_at or job.started_at or job.created_at
            age = max(0.0, (check_now - ref_ts).total_seconds()) if ref_ts else None
            alive = verify_owned_process(job.worker_pid, job.process_start_ticks)

            if not alive:
                liveness = "process_dead"
                safe_recover = True
            elif age is not None and age > hb_timeout:
                # Missing heartbeat does NOT prove the worker stopped — do NOT duplicate execution!
                liveness = "heartbeat_stale_process_alive"
                safe_recover = False
            else:
                liveness = "healthy"
                safe_recover = False

            return WorkerLivenessReport(
                job_id=job.id,
                attempt_number=job.attempt_number,
                status=job.status,
                liveness=liveness,
                worker_pid=job.worker_pid,
                process_verified_alive=alive,
                heartbeat_age_seconds=round(age, 2) if age is not None else None,
                heartbeat_timeout_seconds=hb_timeout,
                safe_to_recover=safe_recover,
            )

    def detect_stale_executions(self, *, now: datetime | None = None) -> list[WorkerLivenessReport]:
        check_now = now or utc_now()
        with self._db.session_scope() as session:
            active_ids = [
                j.id
                for j in SQLAlchemyJobRepository(session).list_by_statuses(
                    (JobStatus.RUNNING.value, JobStatus.CANCELLING.value)
                )
            ]
        return [self.inspect_liveness(jid, now=check_now) for jid in active_ids]


def assert_worker_still_owns_job(
    db_manager: DatabaseManager, *, job_id: str, ownership_token: str
) -> None:
    """Fast guard for worker checkpoints before writing expensive artifacts or DB results."""
    with db_manager.session_scope() as session:
        job = SQLAlchemyJobRepository(session).get_job(job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{job_id}' not found.")
        if job.status in {JobStatus.CANCELLING.value, JobStatus.CANCELLED.value}:
            raise JobOwnershipError(f"Job '{job_id}' is cancelling/cancelled; aborting writes.")
        verify_ownership_token(expected_token=job.ownership_token, provided_token=ownership_token)
