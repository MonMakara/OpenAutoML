"""Step 4 persistence, Alembic migration 0008, rollback, and concurrency tests (AML-110)."""

from datetime import timedelta
from pathlib import Path
import threading

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect

from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.jobs.exceptions import JobOwnershipError, JobStateTransitionError
from app.jobs.models import JobStatus
from app.jobs.state_machine import generate_ownership_token
from app.models.dataset import Dataset, utc_now
from app.models.job import BackgroundJob, JobAttempt, SchedulerLease
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_alembic_0008_upgrade_downgrade_preserves_existing_data(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs_0008.db"
    db_url = f"sqlite:///{db_file}"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    # Start at 0007 and insert an existing Dataset record (historical baseline)
    command.upgrade(cfg, "0007_create_explainability_tables")
    db = DatabaseManager(database_url=db_url)
    with db.session_scope() as session:
        ds = Dataset(
            display_name="Legacy Dataset",
            original_filename="legacy.csv",
            storage_key="legacy.csv",
            file_format="csv",
            file_size_bytes=128,
            sha256_checksum="a" * 64,
            row_count=10,
            column_count=2,
            status="ready",
        )
        session.add(ds)
        session.flush()
        ds_id = ds.id

    # Upgrade to 0008 -> all 5 tables exist & existing dataset preserved
    command.upgrade(cfg, "head")
    eng = create_engine(db_url)
    tables = set(inspect(eng).get_table_names())
    assert {
        "background_jobs",
        "job_attempts",
        "job_dependencies",
        "job_events",
        "scheduler_leases",
    }.issubset(tables)

    with db.session_scope() as session:
        assert session.get(Dataset, ds_id) is not None

    # Downgrade cleanly back to 0007 and re-upgrade to head
    command.downgrade(cfg, "0007_create_explainability_tables")
    tables_after_down = set(inspect(eng).get_table_names())
    assert "background_jobs" not in tables_after_down
    assert "explainability_runs" in tables_after_down
    command.upgrade(cfg, "head")
    db.dispose()


def test_job_repository_crud_fencing_and_concurrent_writes(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'jobs_repo.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)

    tok = generate_ownership_token()
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        parent = repo.create_job(
            BackgroundJob(
                job_type="training",
                display_name="Parent Train",
                entity_id="tr-1",
                status="pending",
            )
        )
        child = repo.create_job(
            BackgroundJob(
                job_type="evaluation",
                display_name="Child Eval",
                entity_id="ev-1",
                status="blocked",
            )
        )
        repo.add_dependency(child.id, parent.id)
        repo.transition_job_status(parent, JobStatus.QUEUED, queued_at=utc_now())
        repo.transition_job_status(
            parent,
            JobStatus.RUNNING,
            attempt_number=1,
            ownership_token=tok,
            worker_id="w-1",
            started_at=utc_now(),
        )
        att = repo.create_attempt(
            JobAttempt(
                job_id=parent.id,
                attempt_number=1,
                status="running",
                worker_id="w-1",
                ownership_token=tok,
            )
        )
        repo.add_event(
            job_id=parent.id,
            attempt_id=att.id,
            event_type="worker_started",
            message="Worker started attempt 1",
        )
        repo.upsert_lease(
            SchedulerLease(
                lease_name="primary",
                scheduler_id="sched-1",
                host_pid=1234,
                expires_at=utc_now() + timedelta(seconds=30),
            )
        )
        parent_id = parent.id

    # Stale token rejected; valid token succeeds; terminal immutability enforced
    stale_tok = generate_ownership_token()
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        job = repo.get_job(parent_id)
        assert job is not None
        with pytest.raises(JobOwnershipError):
            repo.transition_job_status(
                job,
                JobStatus.COMPLETED,
                provided_token=stale_tok,
                require_ownership=True,
            )
        repo.transition_job_status(
            job,
            JobStatus.COMPLETED,
            provided_token=tok,
            require_ownership=True,
            completed_at=utc_now(),
        )
        with pytest.raises(JobStateTransitionError):
            repo.transition_job_status(job, JobStatus.RUNNING)

    # Concurrent multi-threaded event writes under SQLite WAL
    errors: list[Exception] = []

    def _writer(idx: int) -> None:
        try:
            with db.session_scope() as s:
                r = SQLAlchemyJobRepository(s)
                r.add_event(
                    job_id=parent_id,
                    event_type="heartbeat_log",
                    message=f"Concurrent event {idx}",
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors

    with db.session_scope() as session:
        events, total = SQLAlchemyJobRepository(session).list_events(parent_id)
        assert total == 9
        assert len(events) == 9
    db.dispose()
