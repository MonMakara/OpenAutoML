"""Idempotent application startup reconciliation and restart recovery (Step 15 / AML-110)."""

from dataclasses import dataclass, field
import logging
from pathlib import Path

from sqlalchemy.exc import OperationalError

from app.core.database import DatabaseError, DatabaseManager
from app.jobs.models import TERMINAL_JOB_STATUSES, JobStatus, JobType
from app.jobs.worker_manager import verify_owned_process
from app.models.dataset import utc_now
from app.models.evaluation import ModelEvaluation
from app.models.explainability import ExplainabilityRun
from app.models.optimization import OptimizationRun
from app.models.training import TrainingRun
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)


@dataclass
class RecoveryReport:
    preserved_queued: int = 0
    preserved_live_workers: list[str] = field(default_factory=list)
    reconciled_completed: list[str] = field(default_factory=list)
    finalized_cancelled: list[str] = field(default_factory=list)
    marked_interrupted: list[str] = field(default_factory=list)
    cleaned_temp_logs: int = 0

    @property
    def total_reconciled(self) -> int:
        return (
            len(self.reconciled_completed)
            + len(self.finalized_cancelled)
            + len(self.marked_interrupted)
        )


def _lookup_domain_terminal_status(session: object, job_type: str, entity_id: str) -> str | None:
    """Check whether the domain workload record already committed a valid terminal completion."""
    if job_type == JobType.TRAINING.value:
        rec = session.get(TrainingRun, entity_id)  # type: ignore[attr-defined]
        if rec is not None and rec.status in {"completed", "partially_completed"}:
            return rec.status
    elif job_type == JobType.OPTIMIZATION.value:
        rec = session.get(OptimizationRun, entity_id)  # type: ignore[attr-defined]
        if rec is not None and rec.status in {"completed", "partially_completed"}:
            return rec.status
    elif job_type == JobType.EVALUATION.value:
        rec = session.get(ModelEvaluation, entity_id)  # type: ignore[attr-defined]
        if rec is not None and rec.status == "completed":
            return "completed"
    elif job_type == JobType.EXPLAINABILITY.value:
        rec = session.get(ExplainabilityRun, entity_id)  # type: ignore[attr-defined]
        if rec is not None and rec.status == "completed":
            return "completed"
    return None


class StartupRecoveryCoordinator:
    """Reconciles persistent background jobs safely and idempotently on application startup."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        temporary_dir: Path | None = None,
    ) -> None:
        self._db = db_manager
        self._temp_dir = temporary_dir

    def reconcile_on_startup(self) -> RecoveryReport:
        """Inspect persisted jobs & live processes; never duplicate an active worker."""
        report = RecoveryReport()
        now = utc_now()
        active_live_job_ids: set[str] = set()

        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                report.preserved_queued = repo.count_queued_and_blocked()

                in_flight = repo.list_by_statuses(
                    (JobStatus.RUNNING.value, JobStatus.CANCELLING.value)
                )
                for job in in_flight:
                    if verify_owned_process(job.worker_pid, job.process_start_ticks):
                        # Process is still genuinely alive — NEVER start a second worker!
                        active_live_job_ids.add(job.id)
                        report.preserved_live_workers.append(job.id)
                        continue

                    latest = repo.get_latest_attempt(job.id)
                    domain_done = _lookup_domain_terminal_status(
                        session, job.job_type, job.entity_id
                    )

                    if domain_done is not None and not job.cancel_requested:
                        target = JobStatus(domain_done)
                        repo.transition_job_status(
                            job,
                            target,
                            current_stage=target.value,
                            completed_at=now,
                        )
                        if (
                            latest is not None
                            and JobStatus(latest.status) not in TERMINAL_JOB_STATUSES
                        ):
                            repo.update_attempt_fields(
                                latest,
                                status=target.value,
                                completed_at=now,
                            )
                        repo.add_event(
                            job_id=job.id,
                            attempt_id=latest.id if latest else None,
                            event_type="recovery_reconciled_completed",
                            message=(
                                "Startup recovery reconciled job with already-persisted "
                                f"domain status '{target.value}'."
                            ),
                        )
                        report.reconciled_completed.append(job.id)
                    elif job.status == JobStatus.CANCELLING.value or job.cancel_requested:
                        reason = job.cancellation_reason or "Cancelled before application restart."
                        repo.transition_job_status(
                            job,
                            JobStatus.CANCELLED,
                            cancellation_reason=reason,
                            current_stage="cancelled",
                            completed_at=now,
                        )
                        if (
                            latest is not None
                            and JobStatus(latest.status) not in TERMINAL_JOB_STATUSES
                        ):
                            repo.update_attempt_fields(
                                latest,
                                status=JobStatus.CANCELLED.value,
                                completed_at=now,
                                error_code="CANCELLED",
                                error_message=reason,
                            )
                        repo.add_event(
                            job_id=job.id,
                            attempt_id=latest.id if latest else None,
                            event_type="recovery_finalized_cancelled",
                            severity="warning",
                            message=reason,
                        )
                        report.finalized_cancelled.append(job.id)
                    else:
                        msg = (
                            "Job was interrupted because the application or worker stopped "
                            "before completion."
                        )
                        repo.transition_job_status(
                            job,
                            JobStatus.INTERRUPTED,
                            error_code="APPLICATION_RESTART_INTERRUPTED",
                            error_message=msg,
                            current_stage="interrupted",
                            completed_at=now,
                        )
                        if (
                            latest is not None
                            and JobStatus(latest.status) not in TERMINAL_JOB_STATUSES
                        ):
                            repo.update_attempt_fields(
                                latest,
                                status=JobStatus.INTERRUPTED.value,
                                completed_at=now,
                                error_code="APPLICATION_RESTART_INTERRUPTED",
                                error_message=msg,
                            )
                        repo.add_event(
                            job_id=job.id,
                            attempt_id=latest.id if latest else None,
                            event_type="job_interrupted",
                            severity="warning",
                            message=msg,
                        )
                        report.marked_interrupted.append(job.id)
        except (OperationalError, DatabaseError):
            logger.debug("Skipping startup job recovery (tables not yet migrated).")
            return report

        # Clean abandoned temporary worker log files for non-live jobs only
        if self._temp_dir is not None and self._temp_dir.exists():
            for log_file in self._temp_dir.glob("worker_*.log"):
                if log_file.is_symlink() or not log_file.is_file():
                    continue
                if any(jid in log_file.name for jid in active_live_job_ids):
                    continue
                try:
                    log_file.unlink(missing_ok=True)
                    report.cleaned_temp_logs += 1
                except OSError:
                    logger.debug("Unable to clean temp log %s", log_file.name)

        return report
