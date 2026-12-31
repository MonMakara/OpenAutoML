"""Centralized UnifiedJobRuntime coordinating all Milestone 11 background execution subsystems."""

from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import subprocess  # noqa: S404
import threading
import time
from typing import Any

from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.core.database import DatabaseError, DatabaseManager
from app.core.storage import LocalStorageService, StorageService
from app.jobs.cancellation import CancellationOutcome, JobCancellationService
from app.jobs.dependencies import JobDependencyManager
from app.jobs.events import JobObservabilityService
from app.jobs.exceptions import (
    JobNotFoundError,
    JobOwnershipError,
    JobRetryError,
    JobStateTransitionError,
)
from app.jobs.heartbeat import HeartbeatOwnershipService
from app.jobs.maintenance import JobStorageMaintenanceService, MaintenanceReport
from app.jobs.models import (
    JobResourceSpec,
    JobStatus,
    JobSubmissionSpec,
    JobType,
)
from app.jobs.monitoring import SystemTelemetryCollector
from app.jobs.queue import PersistentJobQueue
from app.jobs.recovery import RecoveryReport, StartupRecoveryCoordinator
from app.jobs.resources import ExecutionResourceLimits, ResourceManager
from app.jobs.resume import ResumeCapability, evaluate_resume_eligibility
from app.jobs.retry import RetryDecision, RetryPolicyEngine
from app.jobs.scheduler import ResourceAwareJobScheduler, SchedulerPolicy
from app.jobs.settings_manager import ExecutionSettingsManager, LocalExecutionSettings
from app.jobs.shutdown import GracefulShutdownCoordinator, ShutdownReport
from app.jobs.timeouts import TimeoutEnforcer
from app.jobs.worker_manager import UnifiedWorkerManager, WorkerExitResult, WorkerHandle
from app.repositories.job_repository import SQLAlchemyJobRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DomainExitOutcome:
    """Reconciled domain-level terminal status reported back to UnifiedJobRuntime."""

    status: JobStatus
    error_code: str | None = None
    error_message: str | None = None
    execution_summary: dict[str, Any] | None = None


@dataclass(frozen=True)
class DomainJobHooks:
    """Per-workload callbacks bridging UnifiedJobRuntime with domain tables."""

    on_cancel: Callable[[str], None] | None = None
    on_exit: Callable[[WorkerExitResult], DomainExitOutcome] | None = None
    get_domain_status: Callable[[str], str | None] | None = None
    prepare_retry: Callable[[str], None] | None = None
    prepare_resume: Callable[[str], None] | None = None


class UnifiedJobRuntime:
    """Single modular-monolith coordinator for durable queuing, scheduling, and worker execution."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        settings: Settings,
        storage_service: StorageService | None = None,
        limits: ExecutionResourceLimits | None = None,
        pump_interval_seconds: float = 0.25,
    ) -> None:
        self._db = db_manager
        self._settings = settings
        self._storage = storage_service or LocalStorageService.from_settings(settings)
        self._limits = limits or ExecutionResourceLimits()
        self._pump_interval = max(0.05, float(pump_interval_seconds))

        self._hooks: dict[str, DomainJobHooks] = {}
        self._dispatch_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pump_thread: threading.Thread | None = None

        self.queue = PersistentJobQueue(db_manager, max_queued_jobs=self._limits.max_queued_jobs)
        self.resource_manager = ResourceManager(limits=self._limits)
        self.scheduler = ResourceAwareJobScheduler(
            db_manager=db_manager,
            queue=self.queue,
            policy=SchedulerPolicy(
                max_running_jobs=self._limits.max_concurrent_jobs,
                max_total_cpu_workers=self._limits.max_cpu_workers,
                per_type_limits=dict(self._limits.per_type_limits),
            ),
            resource_check=self._scheduler_resource_check,
        )
        self.worker_manager = UnifiedWorkerManager(
            settings=settings,
            storage_service=self._storage,
            on_worker_exit=self._on_worker_exit,
        )
        self.telemetry = SystemTelemetryCollector(storage_dir=settings.storage_dir)
        self.heartbeat = HeartbeatOwnershipService(db_manager=db_manager)
        self.cancellation = JobCancellationService(
            db_manager=db_manager,
            queue=self.queue,
            worker_manager=self.worker_manager,
            resource_manager=self.resource_manager,
            domain_cancel_hook=self._dispatch_domain_cancel,
        )
        self.timeouts = TimeoutEnforcer(
            db_manager=db_manager,
            worker_manager=self.worker_manager,
            resource_manager=self.resource_manager,
        )
        self.retry_engine = RetryPolicyEngine(db_manager=db_manager)
        self.recovery = StartupRecoveryCoordinator(
            db_manager=db_manager,
            temporary_dir=settings.temporary_dir,
        )
        self.shutdown_coordinator = GracefulShutdownCoordinator(
            db_manager=db_manager,
            scheduler=self.scheduler,
            worker_manager=self.worker_manager,
            resource_manager=self.resource_manager,
        )
        self.dependencies = JobDependencyManager(db_manager=db_manager)
        self.observability = JobObservabilityService(
            db_manager=db_manager,
            settings=settings,
            storage_service=self._storage,
        )
        self.maintenance = JobStorageMaintenanceService(
            db_manager=db_manager,
            settings=settings,
            storage_service=self._storage,
        )
        self.settings_manager = ExecutionSettingsManager(
            storage_dir=settings.storage_dir,
            initial_limits=self._limits,
            on_apply=self._apply_local_settings,
        )
        self._apply_local_settings(self.settings_manager.current)

    def _apply_local_settings(self, cfg: LocalExecutionSettings) -> None:
        self.update_runtime_limits(
            max_concurrent_jobs=cfg.max_concurrent_jobs,
            max_total_cpu_workers=cfg.max_cpu_workers,
            max_queued_jobs=cfg.max_queued_jobs,
            per_type_limits=cfg.per_type_limits,
        )
        updated_limits = self.resource_manager.limits.model_copy(
            update={
                "blas_threads_per_worker": cfg.blas_threads_per_worker,
                "default_job_timeout_seconds": cfg.default_job_timeout_seconds,
                "default_queue_timeout_seconds": cfg.default_queue_timeout_seconds,
                "default_heartbeat_timeout_seconds": cfg.default_heartbeat_timeout_seconds,
                "soft_memory_advisory_mb": cfg.soft_memory_advisory_mb,
                "soft_cpu_advisory_percent": cfg.soft_cpu_advisory_percent,
            }
        )
        self.resource_manager.update_limits(updated_limits)

    def _scheduler_resource_check(self, job: Any) -> bool:
        try:
            cfg = json.loads(job.resource_config_json) if job.resource_config_json else {}
            spec = JobResourceSpec.model_validate(cfg)
        except Exception:  # noqa: BLE001
            spec = JobResourceSpec()
        ok, _reason = self.resource_manager.can_accommodate(job.job_type, spec)
        return ok

    def register_domain_hooks(self, job_type: JobType | str, hooks: DomainJobHooks) -> None:
        self._hooks[JobType(job_type).value] = hooks

    def _dispatch_domain_cancel(self, job_type: str, entity_id: str) -> None:
        hook = self._hooks.get(job_type)
        if hook is not None and hook.on_cancel is not None:
            hook.on_cancel(entity_id)

    def _dispatch_domain_status_lookup(self, job_type: str, entity_id: str) -> str | None:
        hook = self._hooks.get(job_type)
        if hook is not None and hook.get_domain_status is not None:
            return hook.get_domain_status(entity_id)
        return None

    def start(self) -> RecoveryReport | None:
        """Run startup recovery and launch the lightweight background scheduling pump."""
        report: RecoveryReport | None = None
        try:
            report = self.recovery.reconcile_on_startup()
        except (OperationalError, DatabaseError):
            # Minimal test databases may not have run migrations before app boot.
            logger.debug("Skipping startup job reconciliation (tables not migrated yet).")
        self._ensure_pump_running()
        self._wake_event.set()
        return report

    def _ensure_pump_running(self) -> None:
        if self._stop_event.is_set():
            return
        with self._dispatch_lock:
            if self._pump_thread is not None and self._pump_thread.is_alive():
                return
            self._pump_thread = threading.Thread(
                target=self._pump_loop,
                daemon=True,
                name="openautoml-job-pump",
            )
            self._pump_thread.start()

    def _pump_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.dispatch_now()
                self.timeouts.enforce_timeouts()
            except (OperationalError, DatabaseError):
                logger.debug("Job pump tick deferred (database unavailable or unmigrated).")
            except Exception:  # noqa: BLE001
                logger.exception("Unexpected error in unified job scheduler pump")
            self._wake_event.wait(timeout=self._pump_interval)
            self._wake_event.clear()

    def _wait_for_exiting_terminal_jobs(self, *, timeout_seconds: float = 2.0) -> None:
        """If an active worker already wrote a terminal domain status and is exiting, reap it cleanly."""
        handles = self.worker_manager.get_active_handles()
        if not handles:
            return
        exiting: list[WorkerHandle] = []
        for handle in handles:
            dom_status = self._dispatch_domain_status_lookup(handle.job_type, handle.entity_id)
            if dom_status in {
                "completed",
                "partially_completed",
                "failed",
                "cancelled",
                "interrupted",
                "timed_out",
            }:
                exiting.append(handle)
        if not exiting:
            return
        deadline = time.monotonic() + max(0.2, float(timeout_seconds))
        for handle in exiting:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                handle.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                continue
        # Allow the watcher thread's `_on_worker_exit` callback to finalize DB state & release slot.
        while time.monotonic() < deadline:
            still_held = any(
                self.worker_manager.get_handle(h.job_id) is not None
                or h.job_id in self.resource_manager._reservations  # noqa: SLF001
                for h in exiting
            )
            if not still_held:
                break
            time.sleep(0.02)

    def submit_job(
        self,
        spec: JobSubmissionSpec,
        *,
        resume_capability: str = ResumeCapability.NONE.value,
    ) -> tuple[str, int]:
        """Validate dependencies, persist to durable queue, and dispatch immediately if capacity allows."""
        self.dependencies.validate_submission(spec)
        job_id, _dedup = self.queue.enqueue(spec, resume_capability=resume_capability)
        self._ensure_pump_running()
        self.dispatch_now()
        handle = self.worker_manager.get_handle(job_id)
        if handle is None:
            self._wait_for_exiting_terminal_jobs(timeout_seconds=2.0)
            self.dispatch_now()
            handle = self.worker_manager.get_handle(job_id)
        pid = handle.pid if handle is not None else 0
        self._wake_event.set()
        return job_id, pid

    def dispatch_now(self) -> list[WorkerHandle]:
        """Claim and start all eligible jobs up to current capacity bounds."""
        handles: list[WorkerHandle] = []
        with self._dispatch_lock:
            if self._stop_event.is_set():
                return handles
            tickets = self.scheduler.schedule_available_batch()
            for ticket in tickets:
                try:
                    spec = JobResourceSpec.model_validate(ticket.resource_config or {})
                except Exception:  # noqa: BLE001
                    spec = JobResourceSpec()
                self.resource_manager.reserve(ticket.job_id, ticket.job_type, spec)
                try:
                    handle = self.worker_manager.start_worker(ticket)
                except Exception as exc:  # noqa: BLE001
                    self.resource_manager.release(ticket.job_id)
                    try:
                        self.heartbeat.finalize_attempt_with_ownership(
                            job_id=ticket.job_id,
                            attempt_id=ticket.attempt_id,
                            ownership_token=ticket.ownership_token,
                            target_status=JobStatus.FAILED,
                            exit_code=-1,
                            error_code="worker_spawn_failed",
                            error_message=f"Failed to launch worker subprocess: {exc}",
                        )
                    except Exception:  # noqa: BLE001
                        logger.exception("Failed recording spawn failure for job %s", ticket.job_id)
                    continue

                try:
                    self.heartbeat.register_worker_process(
                        job_id=ticket.job_id,
                        attempt_id=ticket.attempt_id,
                        ownership_token=ticket.ownership_token,
                        worker_pid=handle.pid,
                        process_start_ticks=handle.process_start_ticks,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("Failed registering worker PID for job %s", ticket.job_id)
                handles.append(handle)
        return handles

    def _on_worker_exit(self, result: WorkerExitResult) -> None:
        """Reconcile domain state, finalize job & attempt with ownership fencing, and wake scheduler."""
        try:
            hook = self._hooks.get(result.job_type)
            if hook is not None and hook.on_exit is not None:
                outcome = hook.on_exit(result)
            else:
                outcome = DomainExitOutcome(
                    status=JobStatus.COMPLETED if result.exit_code == 0 else JobStatus.FAILED,
                    error_code=None if result.exit_code == 0 else "worker_exit_nonzero",
                    error_message=(
                        None
                        if result.exit_code == 0
                        else f"Worker subprocess exited with code {result.exit_code}."
                    ),
                )

            try:
                self.heartbeat.finalize_attempt_with_ownership(
                    job_id=result.job_id,
                    attempt_id=result.attempt_id,
                    ownership_token=result.ownership_token,
                    target_status=outcome.status,
                    exit_code=result.exit_code,
                    error_code=outcome.error_code,
                    error_message=outcome.error_message,
                    log_storage_key=result.log_storage_key,
                    duration_seconds=result.duration_seconds,
                    execution_summary=outcome.execution_summary,
                )
            except (JobOwnershipError, JobStateTransitionError):
                # Job was already finalized (e.g., by worker directly, cancellation, or timeout).
                with self._db.session_scope() as session:
                    repo = SQLAlchemyJobRepository(session)
                    att = repo.get_attempt(result.attempt_id)
                    if att is not None and result.log_storage_key and not att.log_storage_key:
                        repo.update_attempt_fields(
                            att,
                            log_storage_key=result.log_storage_key,
                            exit_code=result.exit_code,
                            duration_seconds=result.duration_seconds,
                        )
        except Exception:  # noqa: BLE001
            logger.exception("Error reconciling worker exit for job %s", result.job_id)
        finally:
            self.resource_manager.release(result.job_id)
            self._wake_event.set()

    def get_job_id_by_entity(self, job_type: JobType | str, entity_id: str) -> str | None:
        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                rec = repo.get_job_by_entity(JobType(job_type).value, entity_id)
                return rec.id if rec is not None else None
        except (OperationalError, DatabaseError):
            return None

    def cancel_job(
        self,
        job_id: str,
        *,
        reason: str = "Cancellation requested by user.",
        grace_seconds: float = 2.0,
    ) -> CancellationOutcome:
        outcome = self.cancellation.cancel_job(job_id, reason=reason, grace_seconds=grace_seconds)
        self._wake_event.set()
        return outcome

    def cancel_by_entity(
        self,
        job_type: JobType | str,
        entity_id: str,
        *,
        reason: str = "Cancellation requested by user.",
        grace_seconds: float = 2.0,
    ) -> CancellationOutcome | None:
        job_id = self.get_job_id_by_entity(job_type, entity_id)
        if job_id is None:
            return None
        return self.cancel_job(job_id, reason=reason, grace_seconds=grace_seconds)

    def retry_job(
        self,
        job_id: str,
        *,
        reason: str = "Manual retry requested by user.",
        manual: bool = True,
    ) -> tuple[str, RetryDecision]:
        """Validate retry policy, reset domain state if registered, and re-queue job."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")
            eval_rec = None
            if job.job_type == JobType.EVALUATION.value:
                from app.models.evaluation import ModelEvaluation

                eval_rec = session.get(ModelEvaluation, job.entity_id)
            decision = self.retry_engine.evaluate_retry_eligibility(
                job,
                manual=manual,
                evaluation_record=eval_rec,
            )
            if not decision.eligible:
                raise JobRetryError(decision.reason)
            job_type = job.job_type
            entity_id = job.entity_id

        hook = self._hooks.get(job_type)
        if hook is not None and hook.prepare_retry is not None:
            hook.prepare_retry(entity_id)

        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")
            repo.transition_job_for_retry_or_resume(job, is_resume=False, reason=reason)
            repo.add_event(
                job_id=job_id,
                event_type="retry_scheduled",
                message=f"Retry scheduled (attempt #{job.attempt_number + 1}): {reason}",
            )

        self._ensure_pump_running()
        self.dispatch_now()
        self._wake_event.set()
        return job_id, decision

    def resume_job(
        self,
        job_id: str,
        *,
        reason: str = "Manual resume requested by user.",
        expected_dataset_checksum: str | None = None,
        current_dataset_checksum: str | None = None,
        is_immutable_evaluation: bool = False,
    ) -> dict[str, Any]:
        """Validate resume eligibility, invoke domain resume preparation, and re-queue."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")
            if job.job_type == JobType.EVALUATION.value:
                from app.models.evaluation import ModelEvaluation

                ev = session.get(ModelEvaluation, job.entity_id)
                if ev is not None and ev.is_immutable:
                    is_immutable_evaluation = True
            elig = evaluate_resume_eligibility(
                job_type=job.job_type,
                status=job.status,
                is_immutable=is_immutable_evaluation,
                expected_dataset_checksum=expected_dataset_checksum,
                current_dataset_checksum=current_dataset_checksum,
            )
            if not elig["eligible"]:
                raise JobRetryError(str(elig["reason"]))
            job_type = job.job_type
            entity_id = job.entity_id

        hook = self._hooks.get(job_type)
        if hook is not None and hook.prepare_resume is not None:
            hook.prepare_resume(entity_id)

        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Background job '{job_id}' not found.")
            repo.transition_job_for_retry_or_resume(job, is_resume=True, reason=reason)
            repo.add_event(
                job_id=job_id,
                event_type="resume_requested",
                message=f"Resume requested ({elig['capability']}): {reason}",
            )

        self._ensure_pump_running()
        self.dispatch_now()
        self._wake_event.set()
        return {
            "job_id": job_id,
            "capability": elig["capability"],
            "preserves_completed_units": elig["preserves_completed_units"],
            "disclosure": elig["disclosure"],
        }

    def run_storage_maintenance(
        self,
        *,
        temp_file_max_age_seconds: int = 3600,
    ) -> MaintenanceReport:
        cfg = self.settings_manager.current
        active_ids = {h.job_id for h in self.worker_manager.get_active_handles()}
        return self.maintenance.run_cleanup(
            log_retention_days=cfg.log_retention_days,
            event_retention_days=cfg.event_retention_days,
            temp_file_max_age_seconds=temp_file_max_age_seconds,
            active_job_ids=active_ids,
        )

    def shutdown(self, *, grace_seconds: float = 3.0) -> ShutdownReport:
        """Stop pump, stop intake, terminate active workers gracefully, preserve queued jobs."""
        self._stop_event.set()
        self._wake_event.set()
        if self._pump_thread is not None and self._pump_thread.is_alive():
            self._pump_thread.join(timeout=2.0)
        try:
            return self.shutdown_coordinator.shutdown(grace_seconds=grace_seconds)
        except (OperationalError, DatabaseError):
            self.worker_manager.shutdown_all(grace_seconds=grace_seconds)
            return ShutdownReport(
                stopped_active_jobs=[],
                preserved_queued_jobs=0,
                lease_released=False,
                reservations_cleared=0,
            )

    def update_runtime_limits(
        self,
        *,
        max_concurrent_jobs: int | None = None,
        max_total_cpu_workers: int | None = None,
        max_queued_jobs: int | None = None,
        per_type_limits: dict[str, int] | None = None,
    ) -> None:
        """Apply validated local execution limit changes dynamically at runtime."""
        new_policy = SchedulerPolicy(
            max_running_jobs=(
                max_concurrent_jobs
                if max_concurrent_jobs is not None
                else self.scheduler.policy.max_running_jobs
            ),
            max_total_cpu_workers=(
                max_total_cpu_workers
                if max_total_cpu_workers is not None
                else self.scheduler.policy.max_total_cpu_workers
            ),
            per_type_limits=(
                dict(per_type_limits)
                if per_type_limits is not None
                else dict(self.scheduler.policy.per_type_limits)
            ),
            aging_interval_seconds=self.scheduler.policy.aging_interval_seconds,
            lease_ttl_seconds=self.scheduler.policy.lease_ttl_seconds,
            preemption_enabled=False,
        )
        self.scheduler.update_policy(new_policy)
        updated_limits = self.resource_manager.limits.model_copy(
            update={
                "max_concurrent_jobs": new_policy.max_running_jobs,
                "max_cpu_workers": new_policy.max_total_cpu_workers,
                "max_queued_jobs": (
                    max_queued_jobs
                    if max_queued_jobs is not None
                    else self.resource_manager.limits.max_queued_jobs
                ),
                "per_type_limits": dict(new_policy.per_type_limits),
            }
        )
        self.resource_manager.update_limits(updated_limits)
        if max_queued_jobs is not None:
            self.queue.set_max_queued_jobs(max_queued_jobs)
        self._wake_event.set()
