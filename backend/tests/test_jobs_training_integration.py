"""Step 19 integration tests: Training workloads routed through UnifiedJobRuntime (AML-110)."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobType
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_training_submits_and_queues_through_unified_job_runtime(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'train_unified.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    rows = ["x1,x2,y"] + [f"{i * 0.1:.2f},{(i % 5) * 0.5:.2f},{i % 2}" for i in range(60)]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload", files={"file": ("tr.csv", csv_bytes, "text/csv")}
        ).json()
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "Unified Train Exp",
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

        # Submit two training runs back-to-back: per-type cap is 1 so the 2nd queues durably and runs after the 1st!
        run_ids = []
        for idx in range(2):
            resp = client.post(
                "/api/training/runs",
                json={
                    "experiment_id": exp["id"],
                    "config": {
                        "name": f"Unified Run {idx + 1}",
                        "profile": "custom",
                        "include_baseline": True,
                        "candidates": [{"model_id": "logistic_regression"}],
                    },
                },
            )
            assert resp.status_code == 201
            run_ids.append(resp.json()["id"])

        # Both runs must finish cleanly without HTTP 409 rejection
        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline:
            statuses = [
                client.get(f"/api/training/runs/{rid}/status").json()["status"] for rid in run_ids
            ]
            if all(st in TERMINAL_RUN_STATUSES for st in statuses):
                break
            time.sleep(0.15)

        for rid in run_ids:
            assert client.get(f"/api/training/runs/{rid}/status").json()["status"] == "completed"

        # Verify unified background_jobs + job_attempts + job_events persisted for both runs
        deadline_jobs = time.monotonic() + 5.0
        while time.monotonic() < deadline_jobs:
            with app.state.db_manager.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                jobs = [repo.get_job_by_entity(JobType.TRAINING.value, rid) for rid in run_ids]
                if all(j is not None and j.status == JobStatus.COMPLETED.value for j in jobs):
                    break
            time.sleep(0.1)

        with app.state.db_manager.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            for rid in run_ids:
                job = repo.get_job_by_entity(JobType.TRAINING.value, rid)
                assert job is not None
                assert job.status == JobStatus.COMPLETED.value
                assert job.dataset_id == ds["id"]
                assert job.experiment_id == exp["id"]
                attempts = repo.list_attempts(job.id)
                assert len(attempts) == 1
                assert attempts[0].exit_code == 0
                events, ev_total = repo.list_events(job.id)
                assert ev_total >= 2
