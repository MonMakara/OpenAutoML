"""Step 28 tests: Reference-aware storage and lifecycle maintenance (AML-110)."""

from datetime import timedelta
import io
import os
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.jobs.state_machine import generate_ownership_token
from app.main import create_app
from app.models.dataset import Dataset, utc_now
from app.models.job import JobAttempt
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_storage_maintenance_cleans_expired_and_preserves_referenced_and_active_files(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'maint.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()

    with TestClient(app) as client:
        # 1. Create a real dataset file (MUST stay protected)
        stored_ds = storage.save_stream("datasets", io.BytesIO(b"x,y\n1,0\n"), extension=".csv")
        with app.state.db_manager.session_scope() as session:
            session.add(
                Dataset(
                    display_name="Protected DS",
                    original_filename="p.csv",
                    storage_key=stored_ds.storage_key,
                    file_format="csv",
                    file_size_bytes=stored_ds.size_bytes,
                    sha256_checksum=stored_ds.sha256_checksum,
                    row_count=1,
                    column_count=2,
                    status="ready",
                )
            )

        # 2. Create an abandoned old temp worker log + a protected active worker log + settings file
        old_temp = settings.temporary_dir / "worker_oldjob_1.log"
        old_temp.write_text("abandoned worker output", encoding="utf-8")
        old_ts = time.time() - 7200
        os.utime(old_temp, (old_ts, old_ts))

        active_temp = settings.temporary_dir / "worker_activejob_1.log"
        active_temp.write_text("live worker output", encoding="utf-8")
        os.utime(active_temp, (old_ts, old_ts))

        settings_file = settings.temporary_dir / "execution_settings.json"
        settings_file.write_text("{}", encoding="utf-8")
        os.utime(settings_file, (old_ts, old_ts))

        # 3. Create an expired terminal job attempt log + expired event
        expired_log = storage.save_stream("reports", io.BytesIO(b"expired log\n"), extension=".log")
        app.state.unified_job_runtime.scheduler.stop_dispatching()
        job_id, _ = app.state.unified_job_runtime.queue.enqueue(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION, display_name="Old Job", entity_id="rep-old"
            )
        )
        with app.state.db_manager.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            job = repo.get_job(job_id)
            assert job is not None
            old_dt = utc_now() - timedelta(days=90)
            repo.update_job_fields(job, status=JobStatus.COMPLETED.value, completed_at=old_dt)
            existing_att = repo.get_latest_attempt(job_id)
            if existing_att is not None:
                repo.update_attempt_fields(
                    existing_att,
                    status=JobStatus.COMPLETED.value,
                    log_storage_key=expired_log.storage_key,
                    completed_at=old_dt,
                )
            else:
                repo.create_attempt(
                    JobAttempt(
                        id="att-old-1",
                        job_id=job_id,
                        attempt_number=1,
                        status=JobStatus.COMPLETED.value,
                        ownership_token=generate_ownership_token(),
                        log_storage_key=expired_log.storage_key,
                        completed_at=old_dt,
                    )
                )
            ev = repo.add_event(job_id=job_id, event_type="job_completed", message="Old completed")
            ev.created_at = old_dt

        # Run maintenance passing active_job_ids={"activejob"}
        report = app.state.unified_job_runtime.maintenance.run_cleanup(
            log_retention_days=30,
            event_retention_days=30,
            temp_file_max_age_seconds=3600,
            active_job_ids={"activejob"},
        )
        assert report.removed_temp_files == 1
        assert report.removed_expired_attempt_logs == 1
        assert report.pruned_job_events >= 1
        assert report.reclaimed_bytes > 0
        assert report.protected_references_checked >= 1

        # Protected files MUST still exist!
        assert not old_temp.exists()
        assert active_temp.exists()
        assert settings_file.exists()
        assert storage.exists("datasets", stored_ds.storage_key)
        assert not storage.exists("reports", expired_log.storage_key)

        # Maintenance API endpoint also returns clean report
        api_res = client.post("/api/system/maintenance/cleanup")
        assert api_res.status_code == 200
        assert "protected_references_checked" in api_res.json()
