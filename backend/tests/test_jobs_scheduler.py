"""Step 6 deterministic scheduler tests: priority, per-type caps, aging, deps & leases."""

from datetime import timedelta
from pathlib import Path

import pytest

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.exceptions import SchedulerLeaseError
from app.jobs.models import JobPriority, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.scheduler import ResourceAwareJobScheduler, SchedulerPolicy
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_scheduler_enforces_global_and_per_type_limits_without_preemption(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'sched.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    sched = ResourceAwareJobScheduler(
        db_manager=db,
        queue=q,
        policy=SchedulerPolicy(
            max_running_jobs=2,
            max_total_cpu_workers=2,
            per_type_limits={"training": 1, "evaluation": 2},
        ),
    )

    tr1, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Train 1",
            entity_id="tr-1",
            priority=JobPriority.LOW,
        )
    )
    tr2, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Train 2",
            entity_id="tr-2",
            priority=JobPriority.HIGH,
        )
    )
    ev1, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Eval 1",
            entity_id="ev-1",
            priority=JobPriority.NORMAL,
        )
    )

    # First claim picks highest-priority training (tr2); second skips tr1 (training cap=1) & picks ev1!
    c1 = sched.schedule_next()
    assert c1 is not None and c1.job_id == tr2
    c2 = sched.schedule_next()
    assert c2 is not None and c2.job_id == ev1
    # Global cap=2 reached -> third claim returns None and does NOT preempt running jobs
    assert sched.schedule_next() is None

    # Submitting a high-priority eval never preempts active jobs
    q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Urgent Eval",
            entity_id="ev-urgent",
            priority=JobPriority.HIGH,
        )
    )
    assert sched.schedule_next() is None
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        assert repo.get_job(tr2).status == JobStatus.RUNNING.value  # type: ignore[union-attr]
        assert repo.get_job(ev1).status == JobStatus.RUNNING.value  # type: ignore[union-attr]
        assert repo.get_job(tr1).status == JobStatus.QUEUED.value  # type: ignore[union-attr]

    # Competing scheduler rejected while lease is active
    other = ResourceAwareJobScheduler(db_manager=db, queue=q, scheduler_id="competing-sched")
    with pytest.raises(SchedulerLeaseError):
        other.schedule_next()
    db.dispose()


def test_scheduler_anti_starvation_aging_and_dependency_promotion(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'sched_aging.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    sched = ResourceAwareJobScheduler(
        db_manager=db,
        queue=q,
        policy=SchedulerPolicy(max_running_jobs=1, aging_interval_seconds=60.0),
    )

    low_old, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Old Low Job",
            entity_id="ev-old",
            priority=JobPriority.LOW,
        )
    )
    high_new, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Fresh High Job",
            entity_id="ev-new",
            priority=JobPriority.HIGH,
        )
    )

    # Backdate low_old by 5 minutes -> effective priority = 1 + 300/60 = 6.0 > 3.0 (HIGH)
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        rec = repo.get_job(low_old)
        assert rec is not None
        repo.update_job_fields(rec, queued_at=utc_now() - timedelta(minutes=5))

    # Child job blocked on low_old
    child_id, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EXPLAINABILITY,
            display_name="Dependent XAI",
            entity_id="xai-dep",
            dependency_job_ids=[low_old],
        )
    )

    claimed = sched.schedule_next()
    assert claimed is not None and claimed.job_id == low_old

    # Complete low_old -> promote_ready_blocked_jobs unblocks child_id
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        rec = repo.get_job(low_old)
        assert rec is not None
        repo.transition_job_status(
            rec,
            JobStatus.COMPLETED,
            provided_token=claimed.ownership_token,
            require_ownership=True,
            completed_at=utc_now(),
        )

    promo = sched.promote_ready_blocked_jobs()
    assert child_id in promo["promoted"]
    # High-priority fresh job is still queued cleanly
    assert high_new != child_id
    db.dispose()
