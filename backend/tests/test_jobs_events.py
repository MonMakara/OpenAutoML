"""Tests for structured job events and bounded redacted logs (Step 18 / AML-110)."""

from datetime import timedelta
import io
from pathlib import Path

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.jobs.events import JobObservabilityService, sanitize_log_text
from app.jobs.models import JobSubmissionSpec, JobType
from app.jobs.queue import PersistentJobQueue
from app.jobs.state_machine import generate_ownership_token
from app.models.dataset import utc_now
from app.models.job import JobAttempt
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_structured_events_redaction_bounded_logs_and_pruning(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'events.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    db = DatabaseManager(database_url=db_url)
    queue = PersistentJobQueue(db)
    obs = JobObservabilityService(db_manager=db, settings=settings, storage_service=storage)

    job_id, _ = queue.enqueue(
        JobSubmissionSpec(job_type=JobType.TRAINING, display_name="Train", entity_id="tr-obs-1")
    )

    # Emit event containing path + secret token + password + raw rows
    ev = obs.emit_event(
        job_id=job_id,
        event_type="worker_started",
        message=f"Loaded {settings.storage_dir}/datasets/secret.csv with Bearer eyJhbGciOiJIUzI1NiJ9 and password=supersecret",
        details={
            "api_key": "sk-123456",
            "ownership_token": "tok-should-hide",
            "raw_rows": [{"email": "alice@example.com"}],
            "worker_note": f"reading from {tmp_path}/internal/file.txt",
        },
    )
    redacted_marker = "<redacted>"
    assert "supersecret" not in ev.message
    assert "eyJhbGciOiJIUzI1NiJ9" not in ev.message
    assert str(tmp_path) not in ev.message
    assert ev.details["api_key"] == redacted_marker
    assert ev.details["ownership_token"] == redacted_marker
    assert ev.details["raw_rows"] == redacted_marker
    assert str(tmp_path) not in ev.details["worker_note"]

    # Pagination works cleanly
    events, total = obs.get_events(job_id, limit=1, offset=0)
    assert total >= 2  # enqueue event + worker_started
    assert len(events) == 1

    # Stored attempt log is read bounded and redacted
    log_payload = (
        f"Started worker at {tmp_path}/work/run.py\n"
        "token=abc123456789\n" + ("X" * 2500) + "\nDone.\n"
    ).encode("utf-8")
    stored = storage.save_stream("reports", io.BytesIO(log_payload), extension=".log")
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        repo.create_attempt(
            JobAttempt(
                id="att-obs-1",
                job_id=job_id,
                attempt_number=1,
                status="completed",
                ownership_token=generate_ownership_token(),
                log_storage_key=stored.storage_key,
            )
        )

    logs = obs.get_logs(job_id, max_bytes=2048)
    assert logs["source"] == "stored_attempt_log"
    assert logs["truncated"] is True
    assert "abc123456789" not in logs["content"]
    assert str(tmp_path) not in logs["content"]
    assert "[line truncated]" in sanitize_log_text("A" * 2000)

    # Pruning removes old events without touching recent ones
    with db.session_scope() as session:
        repo = SQLAlchemyJobRepository(session)
        old_ev = repo.add_event(job_id=job_id, event_type="job_submitted", message="Old event")
        old_ev.created_at = utc_now() - timedelta(days=60)
    pruned = obs.prune_expired_events(retention_days=30)
    assert pruned == 1
