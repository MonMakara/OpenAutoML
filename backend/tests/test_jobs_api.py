"""Step 23 integration tests for Unified Job Management & System Telemetry REST APIs (AML-110)."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_job_management_and_system_telemetry_endpoints(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'jobs_api.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    rows = ["x1,x2,y"] + [f"{i * 0.1:.2f},{(i % 5) * 0.5:.2f},{i % 2}" for i in range(60)]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        # System telemetry endpoints work cleanly even before any jobs exist
        res_sys = client.get("/api/system/resources")
        assert res_sys.status_code == 200
        body_sys = res_sys.json()
        assert body_sys["system"]["scope"] == "entire_system"
        assert body_sys["application_process"]["scope"] == "application_process"
        assert "hard_enforced_limits" in body_sys["resource_limits"]
        assert "soft_advisory_limits" in body_sys["resource_limits"]

        res_workers = client.get("/api/system/workers")
        assert res_workers.status_code == 200
        assert "scheduler" in res_workers.json()

        res_queue = client.get("/api/system/queue")
        assert res_queue.status_code == 200
        assert res_queue.json()["max_queued_jobs"] >= 1

        # Submit a real training run via API and inspect it via /api/jobs/*
        ds = client.post(
            "/api/datasets/upload", files={"file": ("api_j.csv", csv_bytes, "text/csv")}
        ).json()
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "Jobs API Exp",
                    "target_column": "y",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {"primary_metric": "accuracy"},
                },
            },
        ).json()
        client.post(f"/api/experiments/{exp['id']}/split")
        run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp["id"],
                "config": {
                    "name": "API Training Job",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]

        for _ in range(120):
            if (
                client.get(f"/api/training/runs/{run_id}/status").json()["status"]
                in TERMINAL_RUN_STATUSES
            ):
                break
            time.sleep(0.15)

        # Wait briefly for unified job record finalization
        job_id = None
        for _ in range(50):
            lj = client.get("/api/jobs", params={"job_type": "training"}).json()
            if lj["items"] and lj["items"][0]["status"] == "completed":
                job_id = lj["items"][0]["id"]
                break
            time.sleep(0.1)
        assert job_id is not None

        # Detail, status, events, logs, attempts endpoints
        detail = client.get(f"/api/jobs/{job_id}")
        assert detail.status_code == 200
        d_body = detail.json()
        assert d_body["job"]["status"] == "completed"
        assert d_body["related_route"] == f"#/experiments/{exp['id']}/training"
        assert all(
            a["log_storage_key"] is None for a in d_body["attempts"]
        )  # no internal keys leaked!
        assert str(tmp_path) not in detail.text  # no OS paths leaked!

        st = client.get(f"/api/jobs/{job_id}/status")
        assert st.status_code == 200
        assert st.json()["liveness"]["state"] == "not_running"

        ev = client.get(f"/api/jobs/{job_id}/events")
        assert ev.status_code == 200
        assert ev.json()["total"] >= 2

        logs = client.get(f"/api/jobs/{job_id}/logs")
        assert logs.status_code == 200
        assert str(tmp_path) not in logs.json()["content"]

        atts = client.get(f"/api/jobs/{job_id}/attempts")
        assert atts.status_code == 200
        assert len(atts.json()["items"]) == 1

        # Retrying a completed job is rejected with 409
        retry_bad = client.post(f"/api/jobs/{job_id}/retry", json={"reason": "test"})
        assert retry_bad.status_code == 409

        # Invalid & missing job IDs return 400 / 404 safely
        assert client.get("/api/jobs/not-found-id").status_code == 404
        assert client.get("/api/jobs/..bad!id").status_code == 400

        # Cancel a blocked/queued job via API cleanly
        # Create a queued job while pausing dispatches briefly to verify pre-exec cancel
        app.state.unified_job_runtime.scheduler.stop_dispatching()
        queued_id, _ = app.state.unified_job_runtime.queue.enqueue(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION,
                display_name="Queued Report",
                entity_id="rep-cancel-1",
            )
        )
        c_resp = client.post(f"/api/jobs/{queued_id}/cancel", json={"reason": "No longer needed"})
        assert c_resp.status_code == 200
        assert c_resp.json()["status"] == JobStatus.CANCELLED.value

        # Verify manual retry on a transient failed job re-queues it
        with app.state.db_manager.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            failed_id, _ = app.state.unified_job_runtime.queue.enqueue(
                JobSubmissionSpec(
                    job_type=JobType.REPORT_GENERATION,
                    display_name="Failed Transient Report",
                    entity_id="rep-retry-1",
                )
            )
            fjob = repo.get_job(failed_id)
            assert fjob is not None
            repo.update_job_fields(
                fjob,
                status=JobStatus.FAILED.value,
                error_code="TRANSIENT_DATABASE_LOCK",
                error_message="database is locked temporarily",
            )
        r_resp = client.post(f"/api/jobs/{failed_id}/retry", json={"reason": "Retry after lock"})
        assert r_resp.status_code == 200
        assert r_resp.json()["status"] == JobStatus.QUEUED.value
