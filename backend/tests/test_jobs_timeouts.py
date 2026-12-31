"""Step 12 tests: queue-wait and hard execution timeout enforcement on real worker (AML-110)."""

from datetime import timedelta
from pathlib import Path
import sys

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobResourceSpec, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.resources import ResourceManager
from app.jobs.timeouts import TimeoutEnforcer, TimeoutType
from app.jobs.worker_manager import UnifiedWorkerManager
from app.models.dataset import utc_now
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_queue_wait_and_hard_execution_timeouts_stop_worker(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'timeouts.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    wm = UnifiedWorkerManager(settings=settings)
    rm = ResourceManager()
    enforcer = TimeoutEnforcer(db_manager=db, worker_manager=wm, resource_manager=rm)

    # 1. Queue wait timeout
    q_job, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION,
            display_name="Stuck Queued Eval",
            entity_id="ev-q-to",
            resource_spec=JobResourceSpec(queue_timeout_seconds=10),
        )
    )

    # 2. Execution timeout with real live subprocess
    r_job, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.TRAINING,
            display_name="Runaway Train",
            entity_id="tr-to",
            resource_spec=JobResourceSpec(timeout_seconds=5),
        )
    )
    ticket = q.claim_next_eligible(worker_id="w-to", allowed_job_types={"training"})
    assert ticket is not None and ticket.job_id == r_job
    rm.reserve(r_job, "training", JobResourceSpec())
    handle = wm.start_worker(
        ticket, cmd_override=[sys.executable, "-c", "import time; time.sleep(60)"]
    )

    # Simulate clock advancing 30s -> both queue_wait and execution timeout trigger!
    future_now = utc_now() + timedelta(seconds=30)
    records = enforcer.enforce_timeouts(now=future_now, grace_seconds=0.3)
    by_id = {r.job_id: r for r in records}

    assert q_job in by_id and by_id[q_job].timeout_type == TimeoutType.QUEUE_WAIT.value
    assert r_job in by_id and by_id[r_job].timeout_type == TimeoutType.EXECUTION.value
    assert by_id[r_job].worker_terminated is True
    assert handle.proc.poll() is not None
    assert rm.snapshot()["configured_reservations"]["active_reserved_jobs"] == 0

    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        assert repo.get_job(q_job).status == JobStatus.TIMED_OUT.value  # type: ignore[union-attr]
        assert repo.get_job(r_job).status == JobStatus.TIMED_OUT.value  # type: ignore[union-attr]
    db.dispose()
