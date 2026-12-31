"""Step 31 failure-injection and lifecycle reliability invariant tests (AML-110)."""

from datetime import timedelta
from pathlib import Path
import sys
import time

import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.dependencies import JobDependencyManager
from app.jobs.exceptions import JobDependencyError, JobOwnershipError, SchedulerLeaseError
from app.jobs.heartbeat import HeartbeatOwnershipService
from app.jobs.models import JobResourceSpec, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.recovery import StartupRecoveryCoordinator
from app.jobs.resources import ResourceManager
from app.jobs.retry import FailureCategory, RetryPolicyEngine
from app.jobs.scheduler import ResourceAwareJobScheduler
from app.jobs.timeouts import TimeoutEnforcer
from app.jobs.worker_manager import UnifiedWorkerManager, WorkerExitResult
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_failure_injection_invariants_across_crash_timeout_lease_stale_and_recovery(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'fi_jobs.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    rm = ResourceManager()
    hb = HeartbeatOwnershipService(db)
    sched = ResourceAwareJobScheduler(db_manager=db, queue=q)

    # 1. Duplicate idempotent submission deduplicates cleanly
    spec = JobSubmissionSpec(
        job_type=JobType.REPORT_GENERATION,
        display_name="Idempotent Job",
        entity_id="ent-idem-1",
        idempotency_key="idem-key-1",
    )
    j1, d1 = q.enqueue(spec)
    j2, d2 = q.enqueue(spec)
    assert j1 == j2 and d1 is False and d2 is True

    # 2. Competing scheduler lease rejected while active lease is held
    sched.acquire_or_renew_lease()
    rival = ResourceAwareJobScheduler(db_manager=db, queue=q)
    with pytest.raises(SchedulerLeaseError):
        rival.acquire_or_renew_lease()

    # 3. Controlled worker crash (non-zero exit 42) reconciles cleanly & releases reservation
    exits: list[WorkerExitResult] = []

    def _on_exit(res: WorkerExitResult) -> None:
        exits.append(res)
        try:
            hb.finalize_attempt_with_ownership(
                job_id=res.job_id,
                attempt_id=res.attempt_id,
                ownership_token=res.ownership_token,
                target_status=JobStatus.FAILED,
                exit_code=res.exit_code,
                error_code="WORKER_CRASHED",
                error_message=f"Worker exited unexpectedly (code {res.exit_code}).",
            )
        except JobOwnershipError:
            pass
        rm.release(res.job_id)

    wm = UnifiedWorkerManager(settings=settings, on_worker_exit=_on_exit)
    ticket = sched.schedule_next()
    assert ticket is not None
    rm.reserve(ticket.job_id, ticket.job_type, JobResourceSpec())
    wm.start_worker(ticket, cmd_override=[sys.executable, "-c", "import sys; sys.exit(42)"])

    deadline = time.monotonic() + 10.0
    while not exits and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(exits) == 1 and exits[0].exit_code == 42
    assert rm.snapshot()["configured_reservations"]["active_reserved_jobs"] == 0

    with db.session_scope() as session:
        j_rec = SQLAlchemyJobRepository(session).get_job(j1)
        assert j_rec is not None and j_rec.status == JobStatus.FAILED.value

    # 4. Controlled execution timeout terminates live sleeping subprocess & frees reservation
    t_job_id, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.REPORT_GENERATION,
            display_name="Timeout Job",
            entity_id="ent-to-1",
            resource_spec=JobResourceSpec(timeout_seconds=5),
        )
    )
    t_ticket = sched.schedule_next()
    assert t_ticket is not None and t_ticket.job_id == t_job_id
    rm.reserve(t_ticket.job_id, t_ticket.job_type, JobResourceSpec(timeout_seconds=5))
    t_handle = wm.start_worker(
        t_ticket, cmd_override=[sys.executable, "-c", "import time; time.sleep(30)"]
    )
    hb.register_worker_process(
        job_id=t_ticket.job_id,
        attempt_id=t_ticket.attempt_id,
        ownership_token=t_ticket.ownership_token,
        worker_pid=t_handle.pid,
        process_start_ticks=t_handle.process_start_ticks,
    )

    # 5. Stale heartbeat while worker is still alive MUST report `heartbeat_stale_process_alive`
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        tj = repo.get_job(t_job_id)
        assert tj is not None
        repo.update_job_fields(
            tj,
            started_at=utc_now() - timedelta(seconds=60),
            last_heartbeat_at=utc_now() - timedelta(seconds=300),
        )
    live_report = hb.inspect_liveness(t_job_id)
    assert live_report.liveness == "heartbeat_stale_process_alive"
    assert live_report.safe_to_recover is False

    # Now trigger timeout enforcement -> stops worker process group cleanly
    enforcer = TimeoutEnforcer(db_manager=db, worker_manager=wm, resource_manager=rm)
    timed_out = enforcer.enforce_timeouts(grace_seconds=0.5)
    assert any(r.job_id == t_job_id and r.worker_terminated for r in timed_out)
    assert rm.snapshot()["configured_reservations"]["active_reserved_jobs"] == 0

    # 6. Corrupted artifact failure is strictly blocked from automatic retry
    retry_engine = RetryPolicyEngine(db)
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        corrupt_id, _ = q.enqueue(
            JobSubmissionSpec(job_type=JobType.EVALUATION, display_name="Corrupt", entity_id="ev-c")
        )
        cj = repo.get_job(corrupt_id)
        assert cj is not None
        repo.update_job_fields(
            cj,
            status=JobStatus.FAILED.value,
            error_code="ARTIFACT_INTEGRITY_ERROR",
            error_message="SHA-256 checksum mismatch detected.",
        )
        decision = retry_engine.evaluate_retry_eligibility(cj, manual=False)
        assert decision.eligible is False
        assert decision.category == FailureCategory.CORRUPTED_ARTIFACT.value

    # 7. Invalid cyclic dependency rejected; failed parent cascades cleanly to blocked child
    deps = JobDependencyManager(db)
    parent_id, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Parent", entity_id="p-1")
    )
    child_id, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.REFIT,
            display_name="Child",
            entity_id="c-1",
            dependency_job_ids=[parent_id],
        )
    )
    with pytest.raises(JobDependencyError):
        deps.attach_dependencies(parent_id, [parent_id])
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        pj = repo.get_job(parent_id)
        assert pj is not None
        repo.update_job_fields(pj, status=JobStatus.FAILED.value, error_message="Parent failed")
    promo = sched.promote_ready_blocked_jobs()
    assert child_id in promo["failed_cascade"]

    # 8. Simulated restart recovery is idempotent and preserves queued jobs
    queued_keep, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Keep Queued", entity_id="k-1")
    )
    dead_run, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Dead Run", entity_id="d-1")
    )
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        dj = repo.get_job(dead_run)
        assert dj is not None
        repo.update_job_fields(dj, status=JobStatus.RUNNING.value, worker_pid=999_998)

    recovery = StartupRecoveryCoordinator(db_manager=db, temporary_dir=settings.temporary_dir)
    rep1 = recovery.reconcile_on_startup()
    assert dead_run in rep1.marked_interrupted
    assert rep1.preserved_queued >= 1
    rep2 = recovery.reconcile_on_startup()
    assert rep2.total_reconciled == 0  # Strictly idempotent!

    with db.session_scope() as session:
        kq = SQLAlchemyJobRepository(session).get_job(queued_keep)
        assert kq is not None and kq.status == JobStatus.QUEUED.value

    sched.release_lease()
