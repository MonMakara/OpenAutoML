"""Unified safe job cancellation with cooperative & process-group escalation (Step 11 / AML-110)."""

from collections.abc import Callable
from dataclasses import dataclass
import logging
import threading
import time

from app.core.database import DatabaseManager
from app.jobs.exceptions import JobNotFoundError
from app.jobs.models import TERMINAL_JOB_STATUSES, JobStatus
from app.jobs.queue import PersistentJobQueue
from app.jobs.resources import ResourceManager
from app.jobs.worker_manager import UnifiedWorkerManager, verify_owned_process
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CancellationOutcome:
    job_id: str
    status: str
    cancel_requested: bool
    reason: str
    message: str


class JobCancellationService:
    """Enforces safe `Running -> Cancelling -> Cancelled` semantics with PID reuse guards."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        queue: PersistentJobQueue,
        worker_manager: UnifiedWorkerManager,
        resource_manager: ResourceManager | None = None,
        domain_cancel_hook: Callable[[str, str], None] | None = None,
    ) -> None:
        self._db = db_manager
        self._queue = queue
        self._workers = worker_manager
        self._resources = resource_manager
        self._domain_cancel_hook = domain_cancel_hook

    def cancel_job(
        self,
        job_id: str,
        *,
        reason: str = "Cancellation requested by user.",
        grace_seconds: float = 2.0,
    ) -> CancellationOutcome:
        """Cancel a queued/blocked job immediately or escalate safely for a running job."""
        now = utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")

            cur_status = JobStatus(job.status)
            if cur_status in TERMINAL_JOB_STATUSES:
                return CancellationOutcome(
                    job_id=job_id,
                    status=cur_status.value,
                    cancel_requested=bool(job.cancel_requested),
                    reason=job.cancellation_reason or reason,
                    message=f"Job is already in terminal state '{cur_status.value}'.",
                )

            job_type = job.job_type
            entity_id = job.entity_id
            worker_pid = job.worker_pid
            start_ticks = job.process_start_ticks

            if cur_status in {JobStatus.PENDING, JobStatus.QUEUED, JobStatus.BLOCKED}:
                # Delegate pre-execution cancel to queue atomically after releasing session
                pass
            elif cur_status == JobStatus.RUNNING:
                repo.transition_job_status(
                    job,
                    JobStatus.CANCELLING,
                    cancel_requested=True,
                    cancellation_reason=reason[:500],
                    cancel_requested_at=now,
                    current_stage="cancelling",
                )
                repo.add_event(
                    job_id=job_id,
                    event_type="cancellation_requested",
                    severity="warning",
                    message=reason[:500],
                )

        if cur_status in {JobStatus.PENDING, JobStatus.QUEUED, JobStatus.BLOCKED}:
            final_st = self._queue.cancel_queued(job_id, reason=reason)
            if self._domain_cancel_hook is not None:
                try:
                    self._domain_cancel_hook(job_type, entity_id)
                except Exception:  # noqa: BLE001
                    logger.exception("Domain cancel hook failed for queued job %s", job_id)
            return CancellationOutcome(
                job_id=job_id,
                status=final_st,
                cancel_requested=True,
                reason=reason,
                message="Queued job cancelled before execution started.",
            )

        # Propagate cooperative cancellation flag to domain table
        if self._domain_cancel_hook is not None:
            try:
                self._domain_cancel_hook(job_type, entity_id)
            except Exception:  # noqa: BLE001
                logger.exception("Domain cancel hook failed for running job %s", job_id)

        handle = self._workers.get_handle(job_id)
        process_alive = (handle is not None and handle.proc.poll() is None) or verify_owned_process(
            worker_pid, start_ticks
        )

        if not process_alive:
            self._finalize_cancelled(job_id, reason=reason)
            return CancellationOutcome(
                job_id=job_id,
                status=JobStatus.CANCELLED.value,
                cancel_requested=True,
                reason=reason,
                message="Worker had already exited; job finalized as cancelled.",
            )

        # Never report CANCELLED until the process has genuinely stopped.
        def _escalate_and_finalize() -> None:
            deadline = time.monotonic() + max(0.2, float(grace_seconds))
            while time.monotonic() < deadline:
                h = self._workers.get_handle(job_id)
                if h is None or h.proc.poll() is not None:
                    self._finalize_cancelled(job_id, reason=reason)
                    return
                time.sleep(0.05)
            self._workers.terminate_worker(job_id, grace_seconds=max(0.5, grace_seconds / 2.0))
            self._finalize_cancelled(job_id, reason=reason)

        threading.Thread(
            target=_escalate_and_finalize,
            daemon=True,
            name=f"job-cancel-{job_id[:8]}",
        ).start()
        return CancellationOutcome(
            job_id=job_id,
            status=JobStatus.CANCELLING.value,
            cancel_requested=True,
            reason=reason,
            message="Cancellation requested; awaiting confirmed worker termination.",
        )

    def _finalize_cancelled(self, job_id: str, *, reason: str) -> None:
        now = utc_now()
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None or JobStatus(job.status) in TERMINAL_JOB_STATUSES:
                return
            repo.transition_job_status(
                job,
                JobStatus.CANCELLED,
                cancellation_reason=reason[:500],
                completed_at=now,
                current_stage="cancelled",
            )
            latest = repo.get_latest_attempt(job_id)
            if latest is not None and JobStatus(latest.status) not in TERMINAL_JOB_STATUSES:
                repo.update_attempt_fields(
                    latest,
                    status=JobStatus.CANCELLED.value,
                    completed_at=now,
                    error_code="CANCELLED",
                    error_message=reason[:500],
                )
            repo.add_event(
                job_id=job_id,
                attempt_id=latest.id if latest else None,
                event_type="job_cancelled",
                severity="warning",
                message=f"Job confirmed cancelled: {reason[:500]}",
            )
        if self._resources is not None:
            self._resources.release(job_id)
