"""Unified background job manager adapter for hyperparameter optimization (Step 20 / AML-110)."""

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
from app.ml_engine.optimization.common import (
    MAX_CONCURRENT_OPTIMIZATION_RUNS,
    TERMINAL_OPTIMIZATION_STATUSES,
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.models.dataset import utc_now
from app.repositories.optimization_repository import SQLAlchemyOptimizationRepository
from app.services.exceptions import ServiceError
from app.services.unified_job_runtime import DomainExitOutcome, DomainJobHooks, UnifiedJobRuntime

logger = logging.getLogger(__name__)


class OptimizationConcurrencyError(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="OPTIMIZATION_CONCURRENCY_LIMIT", status_code=409)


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


def _map_optimization_status(domain_status: str | None) -> JobStatus:
    mapping = {
        OptimizationRunStatus.COMPLETED.value: JobStatus.COMPLETED,
        OptimizationRunStatus.PARTIALLY_COMPLETED.value: JobStatus.PARTIALLY_COMPLETED,
        OptimizationRunStatus.FAILED.value: JobStatus.FAILED,
        OptimizationRunStatus.CANCELLED.value: JobStatus.CANCELLED,
        OptimizationRunStatus.INTERRUPTED.value: JobStatus.INTERRUPTED,
    }
    return mapping.get(str(domain_status or ""), JobStatus.FAILED)


class OptimizationJobManager:
    """Routes hyperparameter optimization runs through UnifiedJobRuntime preserving completed trials."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent_runs: int = MAX_CONCURRENT_OPTIMIZATION_RUNS,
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
            JobType.OPTIMIZATION,
            DomainJobHooks(
                on_cancel=self._on_domain_cancel,
                on_exit=self._on_domain_exit,
                get_domain_status=self._get_domain_status,
                prepare_retry=self._prepare_domain_continuation,
                prepare_resume=self._prepare_domain_continuation,
            ),
        )

    @property
    def runtime(self) -> UnifiedJobRuntime:
        return self._runtime

    def _get_domain_status(self, run_id: str) -> str | None:
        try:
            with self._db.session_scope() as session:
                run = SQLAlchemyOptimizationRepository(session).get_run(run_id)
                return run.status if run is not None else None
        except (OperationalError, DatabaseError):
            return None

    def _on_domain_cancel(self, run_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            run = repo.get_run(run_id)
            if run is None or run.status in TERMINAL_OPTIMIZATION_STATUSES:
                return
            repo.update_run_fields(
                run,
                cancel_requested=True,
                status=OptimizationRunStatus.CANCELLING.value,
            )

    def _on_domain_exit(self, result: WorkerExitResult) -> DomainExitOutcome:
        run_id = result.entity_id
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                run = repo.get_run(run_id)
                if run is None:
                    return DomainExitOutcome(
                        status=JobStatus.FAILED,
                        error_code="optimization_run_missing",
                        error_message="Optimization run record not found after worker exit.",
                    )
                if run.status not in TERMINAL_OPTIMIZATION_STATUSES:
                    now = utc_now()
                    if run.cancel_requested:
                        repo.update_run_fields(
                            run,
                            status=OptimizationRunStatus.CANCELLED.value,
                            current_stage=OptimizationStage.CANCELLED.value,
                            completed_at=now,
                        )
                        trials, _ = repo.list_trials(run_id)
                        for tr in trials:
                            if tr.status in (TrialStatus.PENDING.value, TrialStatus.RUNNING.value):
                                repo.update_trial_fields(
                                    tr,
                                    status=TrialStatus.CANCELLED.value,
                                    error_code="Cancelled",
                                    error_message="Optimization run was cancelled.",
                                )
                    else:
                        repo.update_run_fields(
                            run,
                            status=OptimizationRunStatus.FAILED.value,
                            current_stage=OptimizationStage.FAILED.value,
                            error_message=(
                                f"Optimization worker exited unexpectedly (code {result.exit_code})."
                            ),
                            completed_at=now,
                        )
                return DomainExitOutcome(
                    status=_map_optimization_status(run.status),
                    error_code=(
                        None if run.status in ("completed", "partially_completed") else run.status
                    ),
                    error_message=run.error_message,
                    execution_summary={
                        "optimization_run_id": run.id,
                        "method": run.method,
                        "completed_trials": run.completed_trials,
                        "failed_trials": run.failed_trials,
                        "pruned_trials": run.pruned_trials,
                        "max_trials": run.max_trials,
                    },
                )
        except Exception:  # noqa: BLE001
            logger.exception("Failed reconciling optimization run %s after worker exit", run_id)
            return DomainExitOutcome(
                status=JobStatus.FAILED,
                error_code="reconciliation_error",
                error_message="Failed reconciling optimization run after worker exit.",
            )

    def _prepare_domain_continuation(self, run_id: str) -> None:
        """Reset run status for continuation while strictly preserving completed trial records."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            run = repo.get_run(run_id)
            if run is None:
                return
            repo.update_run_fields(
                run,
                status=OptimizationRunStatus.PENDING.value,
                current_stage=OptimizationStage.QUEUED.value,
                cancel_requested=False,
                error_message=None,
                completed_at=None,
            )

    def recover_interrupted_runs(self) -> int:
        """Mark stale active optimization runs whose worker process no longer exists as interrupted."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                for run in repo.list_active_runs():
                    job_id = self._runtime.get_job_id_by_entity(JobType.OPTIMIZATION, run.id) or ""
                    if self._runtime.worker_manager.get_handle(job_id) is not None:
                        continue
                    if _pid_is_alive(run.worker_pid):
                        continue
                    repo.mark_run_interrupted(
                        run,
                        "Optimization run was interrupted because the application or worker "
                        "stopped before completion. Completed trial records were preserved.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def get_job_id_for_run(self, run_id: str) -> str | None:
        return self._runtime.get_job_id_by_entity(JobType.OPTIMIZATION, run_id)

    def submit_run(self, run_id: str) -> int:
        """Enqueue a persisted OptimizationRun into UnifiedJobRuntime and dispatch when ready."""
        display_name = f"Optimization Run {run_id[:8]}"
        dataset_id: str | None = None
        experiment_id: str | None = None
        request_cfg: dict[str, str | int] = {}
        try:
            with self._db.session_scope() as session:
                run = SQLAlchemyOptimizationRepository(session).get_run(run_id)
                if run is not None:
                    display_name = run.name or display_name
                    dataset_id = run.dataset_id
                    experiment_id = run.experiment_id
                    request_cfg = {
                        "problem_type": run.problem_type,
                        "method": run.method,
                        "profile": run.profile,
                        "primary_metric": run.primary_metric,
                        "max_trials": run.max_trials,
                    }
        except (OperationalError, DatabaseError):
            pass

        spec = JobSubmissionSpec(
            job_type=JobType.OPTIMIZATION,
            display_name=display_name,
            entity_id=run_id,
            dataset_id=dataset_id,
            experiment_id=experiment_id,
            request_config=request_cfg,
            resource_spec=JobResourceSpec(cpu_workers=1, blas_threads=1),
        )
        try:
            _job_id, pid = self._runtime.submit_job(
                spec, resume_capability=ResumeCapability.CONTINUATION_FROM_COMPLETED_UNITS.value
            )
            return pid
        except JobQueueFullError as exc:
            raise OptimizationConcurrencyError(str(exc)) from exc

    def request_cancel(self, run_id: str, *, grace_seconds: float = 2.0) -> str:
        """Safely cancel an optimization run preserving completed trials."""
        self._on_domain_cancel(run_id)
        outcome = self._runtime.cancel_by_entity(
            JobType.OPTIMIZATION,
            run_id,
            reason="Optimization run cancellation requested by user.",
            grace_seconds=grace_seconds,
        )
        if outcome is not None and outcome.status == JobStatus.CANCELLED.value:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                run = repo.get_run(run_id)
                if run is not None and run.status not in TERMINAL_OPTIMIZATION_STATUSES:
                    repo.update_run_fields(
                        run,
                        status=OptimizationRunStatus.CANCELLED.value,
                        current_stage=OptimizationStage.CANCELLED.value,
                        completed_at=utc_now(),
                    )
            return OptimizationRunStatus.CANCELLED.value
        if outcome is not None:
            return outcome.status

        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            run = repo.get_run(run_id)
            if run is None:
                return OptimizationRunStatus.FAILED.value
            if run.status not in TERMINAL_OPTIMIZATION_STATUSES:
                repo.update_run_fields(
                    run,
                    status=OptimizationRunStatus.CANCELLED.value,
                    current_stage=OptimizationStage.CANCELLED.value,
                    completed_at=utc_now(),
                )
            return OptimizationRunStatus.CANCELLED.value

    def shutdown(self) -> None:
        if self._owns_runtime:
            self._runtime.shutdown()
