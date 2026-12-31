"""Step 15 tests: idempotent startup reconciliation & restart recovery (AML-110)."""

import os
from pathlib import Path

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.recovery import StartupRecoveryCoordinator
from app.jobs.worker_manager import read_process_start_ticks
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_startup_recovery_reconciles_dead_preserves_live_and_queued_and_is_idempotent(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'recovery.db'}"
    temp_dir = tmp_path / "temporary"
    temp_dir.mkdir()
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    q = PersistentJobQueue(db)

    # 1. Dead running training job -> marked interrupted
    j_dead, _ = q.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Dead Train", entity_id="tr-dead")
    )
    q.claim_next_eligible(worker_id="w-dead", allowed_job_types={"training"})
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        rec = repo.get_job(j_dead)
        assert rec is not None
        repo.update_job_fields(rec, worker_pid=999998, process_start_ticks=111)

    # 2. Cancelling job with dead PID -> finalized cancelled
    j_canc, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.OPTIMIZATION, display_name="Cancelling Opt", entity_id="opt-c"
        )
    )
    q.claim_next_eligible(worker_id="w-canc", allowed_job_types={"optimization"})
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        rec = repo.get_job(j_canc)
        assert rec is not None
        repo.transition_job_status(
            rec, JobStatus.CANCELLING, cancel_requested=True, worker_pid=999997
        )

    # 3. Live PID (current process) -> preserved, NEVER interrupted or duplicated
    j_live, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EVALUATION, display_name="Live Eval", entity_id="ev-live"
        )
    )
    q.claim_next_eligible(worker_id="w-live", allowed_job_types={"evaluation"})
    my_pid = os.getpid()
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        rec = repo.get_job(j_live)
        assert rec is not None
        repo.update_job_fields(
            rec, worker_pid=my_pid, process_start_ticks=read_process_start_ticks(my_pid)
        )

    # 4. Queued job -> preserved intact
    j_queued, _ = q.enqueue(
        JobSubmissionSpec(
            job_type=JobType.EXPLAINABILITY, display_name="Queued XAI", entity_id="xai-q"
        )
    )

    # Abandoned temp log cleaned, active live temp log preserved
    abandoned_log = temp_dir / f"worker_{j_dead}_1.log"
    abandoned_log.write_text("stale log", encoding="utf-8")
    live_log = temp_dir / f"worker_{j_live}_1.log"
    live_log.write_text("live log", encoding="utf-8")

    coord = StartupRecoveryCoordinator(db_manager=db, temporary_dir=temp_dir)
    rep1 = coord.reconcile_on_startup()
    assert j_dead in rep1.marked_interrupted
    assert j_canc in rep1.finalized_cancelled
    assert j_live in rep1.preserved_live_workers
    assert rep1.preserved_queued == 1
    assert rep1.cleaned_temp_logs == 1
    assert not abandoned_log.exists()
    assert live_log.exists()

    # Second run is strictly idempotent
    rep2 = coord.reconcile_on_startup()
    assert rep2.total_reconciled == 0
    assert j_live in rep2.preserved_live_workers

    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        assert repo.get_job(j_dead).status == JobStatus.INTERRUPTED.value  # type: ignore[union-attr]
        assert repo.get_job(j_canc).status == JobStatus.CANCELLED.value  # type: ignore[union-attr]
        assert repo.get_job(j_live).status == JobStatus.RUNNING.value  # type: ignore[union-attr]
        assert repo.get_job(j_queued).status == JobStatus.QUEUED.value  # type: ignore[union-attr]
    db.dispose()
