"""Step 16 integration tests for controlled graceful background shutdown (AML-110)."""

from pathlib import Path
import sys

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobResourceSpec, JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.resources import ResourceManager
from app.jobs.scheduler import ResourceAwareJobScheduler
from app.jobs.shutdown import GracefulShutdownCoordinator
from app.jobs.worker_manager import UnifiedWorkerManager
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_graceful_shutdown_stops_active_worker_preserves_queued_and_releases_lease(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'shutdown.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)
    sched = ResourceAwareJobScheduler(db_manager=db, queue=q)
    wm = UnifiedWorkerManager(settings=settings)
    rm = ResourceManager()
    coord = GracefulShutdownCoordinator(
        db_manager=db, scheduler=sched, worker_manager=wm, resource_manager=rm
    )

    running_id, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Active Train", entity_id="tr-sd")
    )
    queued_id, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION, display_name="Queued Eval", entity_id="ev-sd"
        )
    )

    ticket = sched.schedule_next()
    assert ticket is not None and ticket.job_id == running_id
    rm.reserve(running_id, "training", JobResourceSpec())
    handle = wm.start_worker(
        ticket, cmd_override=[sys.executable, "-c", "import time; time.sleep(60)"]
    )

    rep = coord.shutdown(grace_seconds=0.5)
    assert coord.is_shutting_down is True
    assert rep.stopped_workers == 1
    assert running_id in rep.interrupted_jobs
    assert rep.preserved_queued_jobs == 1
    assert rep.lease_released is True
    assert handle.proc.poll() is not None
    assert rm.snapshot()["configured_reservations"]["active_reserved_jobs"] == 0
    assert sched.schedule_next() is None  # Dispatch halted

    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        assert repo.get_job(running_id).status == JobStatus.INTERRUPTED.value  # type: ignore[union-attr]
        assert repo.get_job(queued_id).status == JobStatus.QUEUED.value  # type: ignore[union-attr]
    db.dispose()
