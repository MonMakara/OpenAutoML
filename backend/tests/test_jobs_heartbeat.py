"""Step 10 tests: heartbeat tracking, fencing-token rejection & stale-vs-dead liveness (AML-110)."""

from datetime import timedelta
import os
from pathlib import Path

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.exceptions import JobOwnershipError
from app.jobs.heartbeat import HeartbeatOwnershipService
from app.jobs.models import JobResourceSpec, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.worker_manager import read_process_start_ticks
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_heartbeat_fencing_blocks_stale_worker_and_distinguishes_stale_vs_dead(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'hb.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    hb = HeartbeatOwnershipService(db)

    job_id, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Heartbeat Job",
            entity_id="tr-hb",
            resource_spec=JobResourceSpec(heartbeat_timeout_seconds=10),
        )
    )
    claim1 = q.claim_next_eligible(worker_id="w-1")
    assert claim1 is not None

    # Register live current PID -> healthy
    my_pid = os.getpid()
    my_ticks = read_process_start_ticks(my_pid)
    hb.register_worker_process(
        job_id=job_id,
        attempt_id=claim1.attempt_id,
        ownership_token=claim1.ownership_token,
        worker_pid=my_pid,
        process_start_ticks=my_ticks,
    )
    hb.record_heartbeat(
        job_id=job_id,
        ownership_token=claim1.ownership_token,
        current_stage="fitting",
        progress_current=2,
        progress_total=5,
    )
    rep_ok = hb.inspect_liveness(job_id)
    assert rep_ok.liveness == "healthy"
    assert rep_ok.safe_to_recover is False

    # Backdate heartbeat beyond 10s while PID is STILL alive -> NOT safe to duplicate!
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(job_id)
        assert job is not None
        repo.update_job_fields(job, last_heartbeat_at=utc_now() - timedelta(seconds=60))

    rep_stale = hb.inspect_liveness(job_id)
    assert rep_stale.liveness == "heartbeat_stale_process_alive"
    assert rep_stale.process_verified_alive is True
    assert rep_stale.safe_to_recover is False

    # Simulate dead PID -> process_dead & safe_to_recover=True
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(job_id)
        assert job is not None
        repo.update_job_fields(job, worker_pid=999999, process_start_ticks=12345)

    rep_dead = hb.inspect_liveness(job_id)
    assert rep_dead.liveness == "process_dead"
    assert rep_dead.safe_to_recover is True

    # Mark attempt 1 interrupted, retry as attempt 2 -> stale token from attempt 1 MUST be rejected!
    hb.finalize_attempt_with_ownership(
        job_id=job_id,
        attempt_id=claim1.attempt_id,
        ownership_token=claim1.ownership_token,
        target_status=JobStatus.INTERRUPTED,
        error_message="Worker died",
    )
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(job_id)
        assert job is not None
        repo.transition_job_for_retry_or_resume(job, reason="Manual retry")

    claim2 = q.claim_next_eligible(worker_id="w-2")
    assert claim2 is not None and claim2.attempt_number == 2

    with pytest.raises(JobOwnershipError):
        hb.record_heartbeat(job_id=job_id, ownership_token=claim1.ownership_token)
    with pytest.raises(JobOwnershipError):
        hb.finalize_attempt_with_ownership(
            job_id=job_id,
            attempt_id=claim1.attempt_id,
            ownership_token=claim1.ownership_token,
            target_status=JobStatus.COMPLETED,
        )

    # Attempt 2's valid token succeeds cleanly
    assert (
        hb.finalize_attempt_with_ownership(
            job_id=job_id,
            attempt_id=claim2.attempt_id,
            ownership_token=claim2.ownership_token,
            target_status=JobStatus.COMPLETED,
            exit_code=0,
        )
        == JobStatus.COMPLETED
    )
    db.dispose()
