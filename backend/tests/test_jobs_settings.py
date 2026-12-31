"""Step 27 tests: Validated local execution settings & security-control lockouts (AML-110)."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


def test_local_execution_settings_validation_live_apply_and_security_lockout(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'settings_api.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    with TestClient(app) as client:
        res = client.get("/api/system/settings")
        assert res.status_code == 200
        body = res.json()
        assert "max_concurrent_jobs" in body["live_apply_fields"]
        assert "database_url" in body["restart_required_fields"]
        assert "sha256_model_artifact_integrity_verification" in body["locked_security_controls"]

        # Valid live update applies immediately to scheduler & resource manager
        upd = client.patch(
            "/api/system/settings",
            json={
                "max_concurrent_jobs": 3,
                "max_cpu_workers": 4,
                "max_queued_jobs": 150,
                "polling_interval_ms": 3000,
                "per_type_limits": {"evaluation": 3},
            },
        )
        assert upd.status_code == 200
        assert upd.json()["settings"]["max_concurrent_jobs"] == 3
        assert app.state.unified_job_runtime.scheduler.policy.max_running_jobs == 3
        assert app.state.unified_job_runtime.queue.max_queued_jobs == 150

        # Invalid out-of-range settings rejected with 422
        assert (
            client.patch("/api/system/settings", json={"max_concurrent_jobs": 99}).status_code
            == 422
        )
        assert (
            client.patch(
                "/api/system/settings", json={"max_concurrent_jobs": 4, "max_cpu_workers": 2}
            ).status_code
            == 422
        )

        # Attempting to modify restart-only or disable security controls is strictly blocked (422)
        assert (
            client.patch(
                "/api/system/settings", json={"database_url": "sqlite:///evil.db"}
            ).status_code
            == 422
        )
        assert (
            client.patch("/api/system/settings", json={"disable_sha256": True}).status_code == 422
        )
        assert client.patch("/api/system/settings", json={"allow_shell": True}).status_code == 422
