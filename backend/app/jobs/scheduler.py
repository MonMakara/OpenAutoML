"""Resource-aware, non-preemptive, anti-starvation local job scheduler (Step 6 / AML-110)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any
from uuid import uuid4

from app.core.database import DatabaseManager
from app.jobs.models import JobStatus, JobType
from app.jobs.queue import ClaimedJob, PersistentJobQueue
from app.models.dataset import utc_now
from app.models.job import BackgroundJob
from app.repositories.job_repository import SQLAlchemyJobRepository

DEFAULT_PER_TYPE_LIMITS: dict[str, int] = {
    JobType.TRAINING.value: 1,
    JobType.OPTIMIZATION.value: 1,
    JobType.EVALUATION.value: 2,
    JobType.EXPLAINABILITY.value: 2,
    JobType.REFIT.value: 1,
    JobType.REPORT_GENERATION.value: 2,
}


@dataclass
class SchedulerPolicy:
    """Configurable local scheduling policy (conservative defaults for personal computers)."""

    max_running_jobs: int = 2
    max_total_cpu_workers: int = 2
    per_type_limits: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_PER_TYPE_LIMITS))
    aging_interval_seconds: float = 300.0
    lease_ttl_seconds: int = 30
    preemption_enabled: bool = False  # Strictly non-preemptive by default


def compute_effective_priority(
    job: BackgroundJob,
    *,
    now: datetime,
    aging_interval_seconds: float = 300.0,
) -> float:
    """Compute effective scheduling priority with linear anti-starvation aging."""
    base = float(job.priority_weight)
    queued_at = job.queued_at or job.created_at
    if queued_at is None or aging_interval_seconds <= 0:
        return base
    waited = max(0.0, (now - queued_at).total_seconds())
    return base + (waited / float(aging_interval_seconds))


class ResourceAwareJobScheduler:
    """Transactional, non-preemptive scheduler enforcing concurrency, priority, aging & deps."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        queue: PersistentJobQueue,
        policy: SchedulerPolicy | None = None,
        scheduler_id: str | None = None,
        resource_check: Callable[[BackgroundJob], bool] | None = None,
    ) -> None:
        self._db = db_manager
        self._queue = queue
        self._policy = policy or SchedulerPolicy()
        self._scheduler_id = scheduler_id or f"scheduler-{uuid4().hex[:10]}"
        self._resource_check = resource_check
        self._accepting_new_dispatches = True

    @property
    def scheduler_id(self) -> str:
        return self._scheduler_id

    @property
    def policy(self) -> SchedulerPolicy:
        return self._policy

    def update_policy(self, policy: SchedulerPolicy) -> None:
        self._policy = policy

    def stop_dispatching(self) -> None:
        self._accepting_new_dispatches = False

    def resume_dispatching(self) -> None:
        self._accepting_new_dispatches = True

    def acquire_or_renew_lease(self) -> None:
        self._queue.acquire_scheduler_lease(
            self._scheduler_id, ttl_seconds=self._policy.lease_ttl_seconds
        )

    def release_lease(self) -> bool:
        return self._queue.release_scheduler_lease(self._scheduler_id)

    def promote_ready_blocked_jobs(self) -> dict[str, list[str]]:
        """Promote BLOCKED jobs whose prerequisites succeeded; fail jobs whose prerequisites failed."""
        promoted: list[str] = []
        failed_cascade: list[str] = []
        now = utc_now()

        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            blocked_jobs = repo.list_by_statuses((JobStatus.BLOCKED.value,))
            for job in blocked_jobs:
                deps = repo.list_dependencies(job.id)
                if not deps:
                    repo.transition_job_status(
                        job,
                        JobStatus.QUEUED,
                        queued_at=now,
                        blocked_reason=None,
                        current_stage="queued",
                    )
                    repo.add_event(
                        job_id=job.id,
                        event_type="job_unblocked",
                        message="All prerequisite dependencies satisfied; job queued.",
                    )
                    promoted.append(job.id)
                    continue

                still_waiting: list[str] = []
                failed_parents: list[str] = []
                for dep in deps:
                    parent = repo.get_job(dep.depends_on_job_id)
                    if parent is None:
                        failed_parents.append(f"{dep.depends_on_job_id} (missing)")
                        continue
                    req_statuses = set(json.loads(dep.required_statuses_json or '["completed"]'))
                    if parent.status in req_statuses:
                        continue
                    if parent.status in {
                        JobStatus.FAILED.value,
                        JobStatus.CANCELLED.value,
                        JobStatus.TIMED_OUT.value,
                        JobStatus.INTERRUPTED.value,
                    }:
                        failed_parents.append(f"{parent.id} ({parent.status})")
                    else:
                        still_waiting.append(f"{parent.id} ({parent.status})")

                if failed_parents:
                    reason = "Prerequisite dependency did not complete successfully: " + ", ".join(
                        failed_parents
                    )
                    repo.transition_job_status(
                        job,
                        JobStatus.FAILED,
                        error_code="DEPENDENCY_FAILED",
                        error_message=reason,
                        blocked_reason=reason,
                        current_stage="failed",
                        completed_at=now,
                    )
                    repo.add_event(
                        job_id=job.id,
                        event_type="dependency_failed",
                        severity="error",
                        message=reason,
                    )
                    failed_cascade.append(job.id)
                elif not still_waiting:
                    repo.transition_job_status(
                        job,
                        JobStatus.QUEUED,
                        queued_at=now,
                        blocked_reason=None,
                        current_stage="queued",
                    )
                    repo.add_event(
                        job_id=job.id,
                        event_type="job_unblocked",
                        message="Prerequisite dependencies satisfied; job moved to queue.",
                    )
                    promoted.append(job.id)
                else:
                    job.blocked_reason = (
                        f"Waiting on prerequisite job(s): {', '.join(still_waiting)}"
                    )

        return {"promoted": promoted, "failed_cascade": failed_cascade}

    def _current_running_state(self) -> tuple[int, dict[str, int], int]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            active = repo.list_by_statuses((JobStatus.RUNNING.value, JobStatus.CANCELLING.value))
            by_type: dict[str, int] = {}
            used_cpu = 0
            for j in active:
                by_type[j.job_type] = by_type.get(j.job_type, 0) + 1
                cfg = json.loads(j.resource_config_json or "{}")
                used_cpu += max(1, int(cfg.get("cpu_workers", 1)))
            return len(active), by_type, used_cpu

    def schedule_next(
        self,
        *,
        worker_id_prefix: str = "worker",
        now: datetime | None = None,
    ) -> ClaimedJob | None:
        """Promote ready blocked jobs and claim at most one eligible job honoring all limits."""
        if not self._accepting_new_dispatches:
            return None

        self.acquire_or_renew_lease()
        self.promote_ready_blocked_jobs()

        total_running, running_by_type, used_cpu = self._current_running_state()
        if total_running >= self._policy.max_running_jobs:
            return None

        allowed_types: set[str] = set()
        for jt in JobType:
            cap = int(self._policy.per_type_limits.get(jt.value, 1))
            if running_by_type.get(jt.value, 0) < cap:
                allowed_types.add(jt.value)
        if not allowed_types:
            return None

        eval_now = now or utc_now()
        aging = self._policy.aging_interval_seconds
        max_cpu = self._policy.max_total_cpu_workers

        def _ranker(jobs: list[BackgroundJob]) -> list[BackgroundJob]:
            return sorted(
                jobs,
                key=lambda j: (
                    -compute_effective_priority(j, now=eval_now, aging_interval_seconds=aging),
                    j.queued_at or j.created_at,
                    j.id,
                ),
            )

        def _eligible(job: BackgroundJob) -> bool:
            cfg = json.loads(job.resource_config_json or "{}")
            req_cpu = max(1, int(cfg.get("cpu_workers", 1)))
            if used_cpu + req_cpu > max_cpu and total_running > 0:
                return False
            if self._resource_check is not None and not self._resource_check(job):
                return False
            return True

        worker_id = f"{worker_id_prefix}-{uuid4().hex[:8]}"
        return self._queue.claim_next_eligible(
            worker_id=worker_id,
            allowed_job_types=allowed_types,
            ranker=_ranker,
            eligibility_check=_eligible,
        )

    def schedule_available_batch(self, *, worker_id_prefix: str = "worker") -> list[ClaimedJob]:
        """Claim all eligible jobs up to current global and per-type capacity."""
        claimed: list[ClaimedJob] = []
        for _ in range(max(1, self._policy.max_running_jobs)):
            ticket = self.schedule_next(worker_id_prefix=worker_id_prefix)
            if ticket is None:
                break
            claimed.append(ticket)
        return claimed

    def get_scheduler_status(self) -> dict[str, Any]:
        total_running, by_type, used_cpu = self._current_running_state()
        return {
            "scheduler_id": self._scheduler_id,
            "accepting_dispatches": self._accepting_new_dispatches,
            "preemption_enabled": self._policy.preemption_enabled,
            "max_running_jobs": self._policy.max_running_jobs,
            "running_jobs": total_running,
            "running_by_type": by_type,
            "per_type_limits": dict(self._policy.per_type_limits),
            "reserved_cpu_workers": used_cpu,
            "max_total_cpu_workers": self._policy.max_total_cpu_workers,
            "aging_interval_seconds": self._policy.aging_interval_seconds,
        }
