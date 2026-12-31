"""Unified background job manager adapter for model evaluation jobs (Step 21 / AML-110)."""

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
from app.ml_engine.evaluation.common import (
    MAX_CONCURRENT_EVALUATIONS,
    TERMINAL_EVALUATION_STATUSES,
    EvaluationStatus,
)
from app.models.dataset import utc_now
from app.repositories.evaluation_repository import SQLAlchemyEvaluationRepository
from app.services.exceptions import ServiceError
from app.services.unified_job_runtime import DomainExitOutcome, DomainJobHooks, UnifiedJobRuntime

logger = logging.getLogger(__name__)


class EvaluationConcurrencyError(ServiceError):
    """Raised when the local concurrent evaluation execution cap or queue limit is reached."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="EVALUATION_CONCURRENCY_LIMIT", status_code=409)


def _pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _map_evaluation_status(domain_status: str | None) -> JobStatus:
    mapping = {
        EvaluationStatus.COMPLETED.value: JobStatus.COMPLETED,
        EvaluationStatus.FAILED.value: JobStatus.FAILED,
        EvaluationStatus.CANCELLED.value: JobStatus.CANCELLED,
        EvaluationStatus.INTERRUPTED.value: JobStatus.INTERRUPTED,
    }
    return mapping.get(str(domain_status or ""), JobStatus.FAILED)


class EvaluationJobManager:
    """Routes evaluation jobs through UnifiedJobRuntime preserving M9 held-out immutability."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        max_concurrent: int = MAX_CONCURRENT_EVALUATIONS,
        unified_runtime: UnifiedJobRuntime | None = None,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._max_concurrent = max(1, int(max_concurrent))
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
            JobType.EVALUATION,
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

    def _get_domain_status(self, evaluation_id: str) -> str | None:
        try:
            with self._db.session_scope() as session:
                rec = SQLAlchemyEvaluationRepository(session).get(evaluation_id)
                return rec.status if rec is not None else None
        except (OperationalError, DatabaseError):
            return None

    def _on_domain_cancel(self, evaluation_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.get(evaluation_id)
            if rec is None or rec.status in TERMINAL_EVALUATION_STATUSES or rec.is_immutable:
                return
            repo.update_fields(
                rec,
                cancel_requested=True,
                status=EvaluationStatus.CANCELLING.value,
            )

    def _on_domain_exit(self, result: WorkerExitResult) -> DomainExitOutcome:
        evaluation_id = result.entity_id
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                rec = repo.get(evaluation_id)
                if rec is None:
                    return DomainExitOutcome(
                        status=JobStatus.FAILED,
                        error_code="evaluation_missing",
                        error_message="Evaluation record not found after worker exit.",
                    )
                if rec.status not in TERMINAL_EVALUATION_STATUSES and not rec.is_immutable:
                    now = utc_now()
                    if rec.cancel_requested:
                        repo.update_fields(
                            rec,
                            status=EvaluationStatus.CANCELLED.value,
                            completed_at=now,
                        )
                    else:
                        repo.update_fields(
                            rec,
                            status=EvaluationStatus.FAILED.value,
                            error_message=(
                                f"Evaluation worker exited unexpectedly (code {result.exit_code})."
                            ),
                            completed_at=now,
                        )
                return DomainExitOutcome(
                    status=_map_evaluation_status(rec.status),
                    error_code=None
                    if rec.status == EvaluationStatus.COMPLETED.value
                    else rec.status,
                    error_message=rec.error_message,
                    execution_summary={
                        "evaluation_id": rec.id,
                        "evaluation_source": rec.evaluation_source,
                        "is_immutable": bool(rec.is_immutable),
                        "primary_metric": rec.primary_metric,
                        "primary_metric_value": rec.primary_metric_value,
                    },
                )
        except Exception:  # noqa: BLE001
            logger.exception("Failed reconciling evaluation %s after worker exit", evaluation_id)
            return DomainExitOutcome(
                status=JobStatus.FAILED,
                error_code="reconciliation_error",
                error_message="Failed reconciling evaluation after worker exit.",
            )

    def _prepare_domain_retry(self, evaluation_id: str) -> None:
        with self._db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.get(evaluation_id)
            if rec is None or rec.is_immutable:
                return
            repo.update_fields(
                rec,
                status=EvaluationStatus.PENDING.value,
                cancel_requested=False,
                error_message=None,
                completed_at=None,
            )

    def recover_interrupted_evaluations(self) -> int:
        """Mark stale active evaluations whose worker process no longer exists as interrupted."""
        recovered = 0
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                for rec in repo.list_active():
                    if rec.is_immutable:
                        continue
                    job_id = self._runtime.get_job_id_by_entity(JobType.EVALUATION, rec.id) or ""
                    if self._runtime.worker_manager.get_handle(job_id) is not None:
                        continue
                    if _pid_is_alive(rec.worker_pid):
                        continue
                    repo.mark_interrupted(
                        rec,
                        "Evaluation job was interrupted because the application or worker stopped "
                        "before completion.",
                    )
                    recovered += 1
        except (OperationalError, DatabaseError):
            return 0
        return recovered

    def get_job_id_for_evaluation(self, evaluation_id: str) -> str | None:
        return self._runtime.get_job_id_by_entity(JobType.EVALUATION, evaluation_id)

    def submit(self, evaluation_id: str) -> int:
        """Enqueue a persisted ModelEvaluation into UnifiedJobRuntime and dispatch when ready."""
        display_name = f"Evaluation {evaluation_id[:8]}"
        dataset_id: str | None = None
        experiment_id: str | None = None
        request_cfg: dict[str, str | bool] = {}
        confirmed_held_out = False
        try:
            with self._db.session_scope() as session:
                rec = SQLAlchemyEvaluationRepository(session).get(evaluation_id)
                if rec is not None:
                    scope = rec.evaluation_source or "validation_partition"
                    display_name = f"Evaluation ({scope}) {rec.display_name or rec.model_id}"
                    dataset_id = rec.dataset_id
                    experiment_id = rec.experiment_id
                    confirmed_held_out = scope == "held_out_test"
                    request_cfg = {
                        "evaluation_source": scope,
                        "evaluation_scope": scope,
                        "split_role": "test" if scope == "held_out_test" else "validation",
                        "is_held_out_test": scope == "held_out_test",
                        "problem_type": rec.problem_type,
                    }
        except (OperationalError, DatabaseError):
            pass

        spec = JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name=display_name,
            entity_id=evaluation_id,
            dataset_id=dataset_id,
            experiment_id=experiment_id,
            request_config=request_cfg,
            resource_spec=JobResourceSpec(cpu_workers=1, blas_threads=1),
            confirmed_held_out_evaluation=confirmed_held_out,
        )
        try:
            _job_id, pid = self._runtime.submit_job(
                spec, resume_capability=ResumeCapability.RESTART_FROM_BEGINNING.value
            )
            return pid
        except JobQueueFullError as exc:
            raise EvaluationConcurrencyError(str(exc)) from exc

    def request_cancel(self, evaluation_id: str, *, grace_seconds: float = 2.0) -> str:
        """Request safe cancellation for an evaluation job (immutable records stay untouched)."""
        self._on_domain_cancel(evaluation_id)
        outcome = self._runtime.cancel_by_entity(
            JobType.EVALUATION,
            evaluation_id,
            reason="Evaluation cancellation requested by user.",
            grace_seconds=grace_seconds,
        )
        if outcome is not None and outcome.status == JobStatus.CANCELLED.value:
            with self._db.session_scope() as session:
                repo = SQLAlchemyEvaluationRepository(session)
                rec = repo.get(evaluation_id)
                if (
                    rec is not None
                    and rec.status not in TERMINAL_EVALUATION_STATUSES
                    and not rec.is_immutable
                ):
                    repo.update_fields(
                        rec,
                        status=EvaluationStatus.CANCELLED.value,
                        completed_at=utc_now(),
                    )
            return EvaluationStatus.CANCELLED.value
        if outcome is not None:
            return outcome.status

        with self._db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.get(evaluation_id)
            if rec is None:
                return EvaluationStatus.FAILED.value
            if rec.status not in TERMINAL_EVALUATION_STATUSES and not rec.is_immutable:
                repo.update_fields(
                    rec,
                    status=EvaluationStatus.CANCELLED.value,
                    completed_at=utc_now(),
                )
            return rec.status

    def shutdown(self) -> None:
        if self._owns_runtime:
            self._runtime.shutdown()
