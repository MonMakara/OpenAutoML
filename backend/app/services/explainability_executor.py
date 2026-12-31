"""Unified background job manager adapter for explainability runs (Step 22 / AML-110)."""

import logging
import os

from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.core.database import DatabaseError, DatabaseManager
from app.jobs.exceptions import JobQueueFullError
from app.jobs.models import JobResourceSpec, JobStatus, JobSubmissionSpec, JobType
from app.jobs.resources import ExecutionResourceLimits
from app.jobs.resume import ResumeCapability
from app.jobs.worker_manager import WorkerExitResult
from app.models.dataset import utc_now
from app.repositories.explainability_repository import SQLAlchemyExplainabilityRepository
from app.services.exceptions import ServiceError
from app.services.unified_job_runtime import DomainExitOutcome, DomainJobHooks, UnifiedJobRuntime

logger = logging.getLogger(__name__)
MAX_CONCURRENT_XAI_RUNS = 2
TERMINAL_XAI_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})


class ExplainabilityConcurrencyError(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="EXPLAINABILITY_CONCURRENCY_LIMIT", status_code=409)


def _pid_is_alive(pid: int | None) -> bool:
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


def _map_xai_status(domain_status: str | None) -> JobStatus:
    mapping = {
        "completed": JobStatus.COMPLETED,
        "failed": JobStatus.FAILED,
        "cancelled": JobStatus.CANCELLED,
        "interrupted": JobStatus.INTERRUPTED,
    }
    return mapping.get(str(domain_status or ""), JobStatus.FAILED)


class ExplainabilityJobManager:
    """Routes explainability runs through UnifiedJobRuntime with crash reconciliation & non-blocking cancel."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent_runs: int = MAX_CONCURRENT_XAI_RUNS,
        unified_runtime: UnifiedJobRuntime | None = None,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._max_concurrent = max(1, int(max_concurrent_runs))
        self._owns_runtime = unified_runtime is None
        self._runtime = unified_runtime or UnifiedJobRuntime(
            db_manager=db_manager,
            settings=settings,
            limits=ExecutionResourceLimits(
                max_concurrent_jobs=self._max_concurrent,
                max_cpu_workers=self._max_concurrent,
            ),
        )
        self._runtime.register_domain_hooks(
            JobType.EXPLAINABILITY,
            DomainJobHooks(
                on_cancel=self._on_domain_cancel,
                on_exit=self._on_domain_exit,
                get_domain_status=self._get_domain_status,
                prepare_retry=self._prepare_domain_retry,
            ),
        )

    @property
    def runtime(self) -> UnifiedJobRuntime:
        return self._runtime

    def _get_domain_status(self, run_id: str) -> str | None:
        try:
            with self._db.session_scope() as session:
                rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
                return rec.status if rec is not None else None
        except (OperationalError, DatabaseError):
            return None

    def _on_domain_cancel(self, run_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            rec = repo.get(run_id)
            if rec is None or rec.status in TERMINAL_XAI_STATUSES:
                return
            repo.update_fields(rec, cancel_requested=True, status="cancelling")

    def _on_domain_exit(self, result: WorkerExitResult) -> DomainExitOutcome:
        run_id = result.entity_id
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                rec = repo.get(run_id)
                if rec is None:
                    return DomainExitOutcome(
                        status=JobStatus.FAILED,
                        error_code="explainability_run_missing",
                        error_message="Explainability run record not found after worker exit.",
                    )
                if rec.status not in TERMINAL_XAI_STATUSES:
                    now = utc_now()
                    if rec.cancel_requested:
                        repo.update_fields(
                            rec,
                            status="cancelled",
                            completed_at=now,
                            error_message="Explainability run cancelled by user.",
                        )
                    else:
                        repo.update_fields(
                            rec,
                            status="failed",
                            completed_at=now,
                            error_message=(
                                f"Explainability worker exited unexpectedly (code {result.exit_code})."
                            ),
                        )
                return DomainExitOutcome(
                    status=_map_xai_status(rec.status),
                    error_code=None if rec.status == "completed" else rec.status,
                    error_message=rec.error_message,
                    execution_summary={
                        "explainability_run_id": rec.id,
                        "model_id": rec.model_id,
                        "artifact_source": rec.artifact_source,
                        "problem_type": rec.problem_type,
                    },
                )
        except Exception:  # noqa: BLE001
            logger.exception("Failed reconciling explainability run %s after worker exit", run_id)
            return DomainExitOutcome(
                status=JobStatus.FAILED,
                error_code="reconciliation_error",
                error_message="Failed reconciling explainability run after worker exit.",
            )

    def _prepare_domain_retry(self, run_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            rec = repo.get(run_id)
            if rec is None:
                return
            repo.update_fields(
                rec,
                status="pending",
                cancel_requested=False,
                error_message=None,
                completed_at=None,
            )

    def recover_interrupted_runs(self) -> int:
        """Mark stale active XAI runs whose worker process no longer exists as `interrupted`."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                for rec in repo.list_active():
                    job_id = (
                        self._runtime.get_job_id_by_entity(JobType.EXPLAINABILITY, rec.id) or ""
                    )
                    if self._runtime.worker_manager.get_handle(job_id) is not None:
                        continue
                    if _pid_is_alive(rec.worker_pid):
                        continue
                    repo.mark_interrupted(
                        rec,
                        "Explainability run was interrupted because the application or worker "
                        "stopped before completion.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def get_job_id_for_run(self, run_id: str) -> str | None:
        return self._runtime.get_job_id_by_entity(JobType.EXPLAINABILITY, run_id)

    def submit_run(self, run_id: str) -> int:
        """Enqueue a persisted ExplainabilityRun into UnifiedJobRuntime and dispatch when ready."""
        display_name = f"Explainability {run_id[:8]}"
        dataset_id: str | None = None
        experiment_id: str | None = None
        request_cfg: dict[str, str] = {}
        try:
            with self._db.session_scope() as session:
                rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
                if rec is not None:
                    display_name = f"Explainability {rec.model_display_name or rec.model_id}"
                    dataset_id = rec.dataset_id
                    experiment_id = rec.experiment_id
                    request_cfg = {
                        "model_id": rec.model_id,
                        "artifact_source": rec.artifact_source,
                        "problem_type": rec.problem_type,
                    }
        except (OperationalError, DatabaseError):
            pass

        spec = JobSubmissionSpec(
            job_type=JobType.EXPLAINABILITY,
            display_name=display_name,
            entity_id=run_id,
            dataset_id=dataset_id,
            experiment_id=experiment_id,
            request_config=request_cfg,
            resource_spec=JobResourceSpec(cpu_workers=1, blas_threads=1),
        )
        try:
            _job_id, pid = self._runtime.submit_job(
                spec, resume_capability=ResumeCapability.RESTART_FROM_BEGINNING.value
            )
            return pid
        except JobQueueFullError as exc:
            raise ExplainabilityConcurrencyError(str(exc)) from exc

    def request_cancel(self, run_id: str, *, grace_seconds: float = 2.0) -> str:
        """Non-blocking cancellation escalating safely via UnifiedJobRuntime."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            rec = repo.get(run_id)
            if rec is None:
                return "not_found"
            if rec.status in TERMINAL_XAI_STATUSES:
                return rec.status
            repo.update_fields(rec, cancel_requested=True, status="cancelling")

        outcome = self._runtime.cancel_by_entity(
            JobType.EXPLAINABILITY,
            run_id,
            reason="Explainability run cancellation requested by user.",
            grace_seconds=grace_seconds,
        )
        if outcome is not None and outcome.status == JobStatus.CANCELLED.value:
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                rec = repo.get(run_id)
                if rec is not None and rec.status not in TERMINAL_XAI_STATUSES:
                    repo.update_fields(
                        rec,
                        status="cancelled",
                        completed_at=utc_now(),
                        error_message="Explainability run cancelled by user.",
                    )
            return "cancelled"
        if outcome is not None:
            return outcome.status
        return "cancelling"

    def shutdown(self) -> None:
        if self._owns_runtime:
            self._runtime.shutdown()
