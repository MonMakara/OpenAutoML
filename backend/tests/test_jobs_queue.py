"""Step 5 tests: durable local SQLite queue, atomic claiming, lease & restart preservation."""

from pathlib import Path
import threading

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.exceptions import JobQueueFullError, SchedulerLeaseError
from app.jobs.models import JobPriority, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import ClaimedJob, PersistentJobQueue
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_queue_priority_idempotency_limit_cancel_and_restart_preservation(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'queue.db'}"
    upgrade_to_head(database_url=db_url)
    db1 = DatabaseManager(database_url=db_url)
    q1 = PersistentJobQueue(db1, max_queued_jobs=3)

    j_low, dup1 = q1.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Low Job",
            entity_id="tr-low",
            priority=JobPriority.LOW,
            idempotency_key="idem-low",
        )
    )
    assert dup1 is False

    # Duplicate idempotency key returns existing job without inflating queue
    j_low_dup, dup2 = q1.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Low Job Duplicate",
            entity_id="tr-low",
            priority=JobPriority.LOW,
            idempotency_key="idem-low",
        )
    )
    assert dup2 is True
    assert j_low_dup == j_low

    j_high, _ = q1.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="High Eval",
            entity_id="ev-high",
            priority=JobPriority.HIGH,
        )
    )
    j_norm, _ = q1.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EXPLAINABILITY,
            display_name="Normal XAI",
            entity_id="xai-norm",
            priority=JobPriority.NORMAL,
        )
    )

    # Queue limit (3) blocks 4th job
    with pytest.raises(JobQueueFullError):
        q1.enqueue(
            JobSubmissionSpec(
                job_type=JobType.TRAINING,
                display_name="Overflow Job",
                entity_id="tr-overflow",
            )
        )

    # Pre-execution cancel frees capacity and transitions to cancelled
    assert q1.cancel_queued(j_norm, reason="User changed mind") == JobStatus.CANCELLED.value
    db1.dispose()

    # Simulated restart: fresh DatabaseManager + PersistentJobQueue sees surviving queued jobs
    db2 = DatabaseManager(database_url=db_url)
    q2 = PersistentJobQueue(db2, max_queued_jobs=3)
    first_claim = q2.claim_next_eligible(worker_id="worker-A")
    assert first_claim is not None
    assert first_claim.job_id == j_high
    assert first_claim.attempt_number == 1

    second_claim = q2.claim_next_eligible(worker_id="worker-B")
    assert second_claim is not None
    assert second_claim.job_id == j_low

    assert q2.claim_next_eligible(worker_id="worker-C") is None
    db2.dispose()


def test_atomic_competing_claims_and_single_scheduler_lease(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'queue_race.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db, max_queued_jobs=10)

    # Single-scheduler lease rejects competing instance while live
    q.acquire_scheduler_lease("sched-alpha", ttl_seconds=60)
    with pytest.raises(SchedulerLeaseError):
        q.acquire_scheduler_lease("sched-beta", ttl_seconds=60)
    assert q.release_scheduler_lease("sched-alpha") is True
    # After release, another scheduler can acquire cleanly
    q.acquire_scheduler_lease("sched-beta", ttl_seconds=60)

    # Enqueue 1 job and race 6 threads to claim it — strictly 1 succeeds!
    job_id, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Race Job",
            entity_id="tr-race",
        )
    )
    claims: list[ClaimedJob] = []
    lock = threading.Lock()

    def _claimer(idx: int) -> None:
        c = q.claim_next_eligible(worker_id=f"w-{idx}")
        if c is not None:
            with lock:
                claims.append(c)

    threads = [threading.Thread(target=_claimer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(claims) == 1
    assert claims[0].job_id == job_id
    with db.session_scope() as session:
        assert len(SQLAlchemyJobRepository(session).list_attempts(job_id)) == 1
    db.dispose()
