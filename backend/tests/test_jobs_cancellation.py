"""Step 11 integration tests for unified safe cancellation (AML-110)."""

from pathlib import Path
import sys
import time

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.cancellation import JobCancellationService
from app.jobs.heartbeat import HeartbeatOwnershipService
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.resources import ResourceManager
from app.jobs.worker_manager import UnifiedWorkerManager
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_unified_cancellation_for_queued_and_running_workers(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cancel.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    wm = UnifiedWorkerManager(settings=settings)
    rm = ResourceManager()
    hb = HeartbeatOwnershipService(db)
    canceller = JobCancellationService(
        db_manager=db, queue=q, worker_manager=wm, resource_manager=rm
    )

    # 1. Queued job cancels immediately
    queued_id, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.EVALUATION, display_name="Queued Eval", entity_id="ev-1")
    )
    out1 = canceller.cancel_job(queued_id, reason="Not needed")
    assert out1.status == JobStatus.CANCELLED.value

    # 2. Running worker transitions RUNNING -> CANCELLING -> CANCELLED only after process stops
    run_id, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Long Train", entity_id="tr-long")
    )
    ticket = q.claim_next_eligible(worker_id="w-cancel")
    assert ticket is not None
    handle = wm.start_worker(
        ticket, cmd_override=[sys.executable, "-c", "import time; time.sleep(30)"]
    )
    hb.register_worker_process(
        job_id=run_id,
        attempt_id=ticket.attempt_id,
        ownership_token=ticket.ownership_token,
        worker_pid=handle.pid,
        process_start_ticks=handle.process_start_ticks,
    )

    out2 = canceller.cancel_job(run_id, reason="User stopped training", grace_seconds=0.3)
    assert out2.status == JobStatus.CANCELLING.value

    deadline = time.monotonic() + 5.0
    final_status = None
    while time.monotonic() < deadline:
        with db.session_scope() as session:
            rec = SQLAlchemyJobRepository(session).get_job(run_id)
            assert rec is not None
            if rec.status == JobStatus.CANCELLED.value:
                final_status = rec.status
                break
        time.sleep(0.1)

    assert final_status == JobStatus.CANCELLED.value
    assert handle.proc.poll() is not None
    db.dispose()
