"""Unified background job manager adapter for supervised training runs (Step 19 / AML-110)."""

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
from app.ml_engine.training.common import (
    MAX_CONCURRENT_TRAINING_RUNS,
    TERMINAL_RUN_STATUSES,
    CandidateStatus,
    TrainingRunStatus,
    TrainingStage,
)
from app.models.dataset import utc_now
from app.repositories.training_repository import SQLAlchemyTrainingRepository
from app.services.exceptions import ServiceError
from app.services.unified_job_runtime import DomainExitOutcome, DomainJobHooks, UnifiedJobRuntime

logger = logging.getLogger(__name__)


class TrainingConcurrencyError(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="TRAINING_CONCURRENCY_LIMIT", status_code=409)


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


def _map_training_status(domain_status: str | None) -> JobStatus:
    mapping = {
        TrainingRunStatus.COMPLETED.value: JobStatus.COMPLETED,
        TrainingRunStatus.PARTIALLY_COMPLETED.value: JobStatus.PARTIALLY_COMPLETED,
        TrainingRunStatus.FAILED.value: JobStatus.FAILED,
        TrainingRunStatus.CANCELLED.value: JobStatus.CANCELLED,
        TrainingRunStatus.INTERRUPTED.value: JobStatus.INTERRUPTED,
    }
    return mapping.get(str(domain_status or ""), JobStatus.FAILED)


class TrainingJobManager:
    """Routes training runs through UnifiedJobRuntime while preserving domain semantics."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent_runs: int = MAX_CONCURRENT_TRAINING_RUNS,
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
            JobType.TRAINING,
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
                run = SQLAlchemyTrainingRepository(session).get_run(run_id)
                return run.status if run is not None else None
        except (OperationalError, DatabaseError):
            return None

    def _on_domain_cancel(self, run_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            run = repo.get_run(run_id)
            if run is None or run.status in TERMINAL_RUN_STATUSES:
                return
            repo.update_run_fields(
                run,
                cancel_requested=True,
                status=TrainingRunStatus.CANCELLING.value,
            )

    def _on_domain_exit(self, result: WorkerExitResult) -> DomainExitOutcome:
        run_id = result.entity_id
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                run = repo.get_run(run_id)
                if run is None:
                    return DomainExitOutcome(
                        status=JobStatus.FAILED,
                        error_code="training_run_missing",
                        error_message="Training run record not found after worker exit.",
                    )
                if run.status not in TERMINAL_RUN_STATUSES:
                    now = utc_now()
                    if run.cancel_requested:
                        repo.update_run_fields(
                            run,
                            status=TrainingRunStatus.CANCELLED.value,
                            current_stage=TrainingStage.CANCELLED.value,
                            completed_at=now,
                        )
                        for cand in repo.list_candidates(run_id):
                            if cand.status in (
                                CandidateStatus.PENDING.value,
                                CandidateStatus.RUNNING.value,
                            ):
                                repo.update_candidate_fields(
                                    cand,
                                    status=CandidateStatus.CANCELLED.value,
                                    error_code="Cancelled",
                                    error_message="Training run was cancelled.",
                                )
                    else:
                        repo.update_run_fields(
                            run,
                            status=TrainingRunStatus.FAILED.value,
                            current_stage=TrainingStage.FAILED.value,
                            error_message=(
                                f"Training worker exited unexpectedly (code {result.exit_code})."
                            ),
                            completed_at=now,
                        )
                return DomainExitOutcome(
                    status=_map_training_status(run.status),
                    error_code=None
                    if run.status in ("completed", "partially_completed")
                    else run.status,
                    error_message=run.error_message,
                    execution_summary={
                        "training_run_id": run.id,
                        "completed_candidates": run.completed_candidates,
                        "failed_candidates": run.failed_candidates,
                        "total_candidates": run.total_candidates,
                    },
                )
        except Exception:  # noqa: BLE001
            logger.exception("Failed reconciling training run %s after worker exit", run_id)
            return DomainExitOutcome(
                status=JobStatus.FAILED,
                error_code="reconciliation_error",
                error_message="Failed reconciling training run after worker exit.",
            )

    def _prepare_domain_retry(self, run_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            run = repo.get_run(run_id)
            if run is None:
                return
            repo.update_run_fields(
                run,
                status=TrainingRunStatus.PENDING.value,
                current_stage=TrainingStage.QUEUED.value,
                cancel_requested=False,
                error_message=None,
                completed_at=None,
                completed_candidates=0,
                failed_candidates=0,
            )
            for cand in repo.list_candidates(run_id):
                repo.update_candidate_fields(
                    cand,
                    status=CandidateStatus.PENDING.value,
                    error_code=None,
                    error_message=None,
                )

    def recover_interrupted_runs(self) -> int:
        """Mark stale active training runs whose worker process no longer exists as `interrupted`."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                for run in repo.list_active_runs():
                    if (
                        self._runtime.worker_manager.get_handle(
                            self._runtime.get_job_id_by_entity(JobType.TRAINING, run.id) or ""
                        )
                        is not None
                    ):
                        continue
                    if _pid_is_alive(run.worker_pid):
                        continue
                    repo.mark_run_interrupted(
                        run,
                        "Training run was interrupted because the application or worker stopped "
                        "before completion.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def get_job_id_for_run(self, run_id: str) -> str | None:
        return self._runtime.get_job_id_by_entity(JobType.TRAINING, run_id)

    def submit_run(self, run_id: str) -> int:
        """Enqueue a persisted TrainingRun into UnifiedJobRuntime and dispatch when capacity allows."""
        display_name = f"Training Run {run_id[:8]}"
        dataset_id: str | None = None
        experiment_id: str | None = None
        request_cfg: dict[str, str] = {}
        try:
            with self._db.session_scope() as session:
                run = SQLAlchemyTrainingRepository(session).get_run(run_id)
                if run is not None:
                    display_name = run.name or display_name
                    dataset_id = run.dataset_id
                    experiment_id = run.experiment_id
                    request_cfg = {
                        "problem_type": run.problem_type,
                        "profile": run.profile,
                        "primary_metric": run.primary_metric,
                    }
        except (OperationalError, DatabaseError):
            pass

        spec = JobSubmissionSpec(
            job_type=JobType.TRAINING,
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
            raise TrainingConcurrencyError(str(exc)) from exc

    def request_cancel(self, run_id: str, *, grace_seconds: float = 2.0) -> str:
        """Request safe cancellation across both UnifiedJobRuntime and TrainingRun."""
        self._on_domain_cancel(run_id)
        outcome = self._runtime.cancel_by_entity(
            JobType.TRAINING,
            run_id,
            reason="Training run cancellation requested by user.",
            grace_seconds=grace_seconds,
        )
        if outcome is not None and outcome.status == JobStatus.CANCELLED.value:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                run = repo.get_run(run_id)
                if run is not None and run.status not in TERMINAL_RUN_STATUSES:
                    now = utc_now()
                    repo.update_run_fields(
                        run,
                        status=TrainingRunStatus.CANCELLED.value,
                        current_stage=TrainingStage.CANCELLED.value,
                        completed_at=now,
                    )
                    for cand in repo.list_candidates(run_id):
                        if cand.status in (
                            CandidateStatus.PENDING.value,
                            CandidateStatus.RUNNING.value,
                        ):
                            repo.update_candidate_fields(
                                cand,
                                status=CandidateStatus.CANCELLED.value,
                                error_code="Cancelled",
                                error_message="Training run was cancelled.",
                            )
            return TrainingRunStatus.CANCELLED.value
        if outcome is not None:
            return outcome.status

        # Fallback if training run predates unified background_jobs table
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            run = repo.get_run(run_id)
            if run is None:
                return TrainingRunStatus.FAILED.value
            if run.status not in TERMINAL_RUN_STATUSES:
                repo.update_run_fields(
                    run,
                    status=TrainingRunStatus.CANCELLED.value,
                    current_stage=TrainingStage.CANCELLED.value,
                    completed_at=utc_now(),
                )
            return TrainingRunStatus.CANCELLED.value

    def shutdown(self) -> None:
        if self._owns_runtime:
            self._runtime.shutdown()
