"""Controlled graceful shutdown coordinator for unified background workers (Step 16)."""

from dataclasses import dataclass, field
import logging

from app.core.database import DatabaseManager
from app.jobs.models import TERMINAL_JOB_STATUSES, JobStatus
from app.jobs.resources import ResourceManager
from app.jobs.scheduler import ResourceAwareJobScheduler
from app.jobs.worker_manager import UnifiedWorkerManager
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)


@dataclass
class ShutdownReport:
    stopped_workers: int = 0
    interrupted_jobs: list[str] = field(default_factory=list)
    preserved_queued_jobs: int = 0
    lease_released: bool = False


class GracefulShutdownCoordinator:
    """Stops intake, preserves queued jobs, terminates active workers & records interrupted state."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        scheduler: ResourceAwareJobScheduler,
        worker_manager: UnifiedWorkerManager,
        resource_manager: ResourceManager | None = None,
    ) -> None:
        self._db = db_manager
        self._scheduler = scheduler
        self._workers = worker_manager
        self._resources = resource_manager
        self._shutting_down = False

    @property
    def is_shutting_down(self) -> bool:
        return self._shutting_down

    def shutdown(self, *, grace_seconds: float = 3.0) -> ShutdownReport:
        """Execute bounded graceful shutdown without falsely marking incomplete jobs completed."""
        self._shutting_down = True
        self._scheduler.stop_dispatching()

        report = ShutdownReport()
        active_handles = self._workers.get_active_handles()
        active_job_ids = [h.job_id for h in active_handles]

        report.stopped_workers = self._workers.terminate_all(grace_seconds=grace_seconds)

        now = utc_now()
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                for job_id in active_job_ids:
                    job = repo.get_job(job_id)
                    if job is None or JobStatus(job.status) in TERMINAL_JOB_STATUSES:
                        continue
                    msg = (
                        "Job execution stopped cleanly during graceful application shutdown; "
                        "partial or incomplete execution was NOT marked completed."
                    )
                    target = (
                        JobStatus.CANCELLED
                        if job.cancel_requested or job.status == JobStatus.CANCELLING.value
                        else JobStatus.INTERRUPTED
                    )
                    repo.transition_job_status(
                        job,
                        target,
                        error_code=(
                            "CANCELLED"
                            if target == JobStatus.CANCELLED
                            else "GRACEFUL_SHUTDOWN_INTERRUPTED"
                        ),
                        error_message=msg,
                        current_stage=target.value,
                        completed_at=now,
                    )
                    latest = repo.get_latest_attempt(job_id)
                    if latest is not None and JobStatus(latest.status) not in TERMINAL_JOB_STATUSES:
                        repo.update_attempt_fields(
                            latest,
                            status=target.value,
                            completed_at=now,
                            error_code=(
                                "CANCELLED"
                                if target == JobStatus.CANCELLED
                                else "GRACEFUL_SHUTDOWN_INTERRUPTED"
                            ),
                            error_message=msg,
                        )
                    repo.add_event(
                        job_id=job_id,
                        attempt_id=latest.id if latest else None,
                        event_type="graceful_shutdown_interrupted",
                        severity="warning",
                        message=msg,
                    )
                    report.interrupted_jobs.append(job_id)

                report.preserved_queued_jobs = repo.count_queued_and_blocked()
        except Exception:  # noqa: BLE001
            logger.exception("Error recording interrupted jobs during graceful shutdown")

        if self._resources is not None:
            for job_id in active_job_ids:
                self._resources.release(job_id)

        try:
            report.lease_released = self._scheduler.release_lease()
        except Exception:  # noqa: BLE001
            logger.exception("Failed releasing scheduler lease during shutdown")

        return report
