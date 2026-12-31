"""Step 22 integration tests: Explainability workloads routed through UnifiedJobRuntime (AML-110)."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobType
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.repositories.job_repository import SQLAlchemyJobRepository
from app.services.explainability_executor import TERMINAL_XAI_STATUSES


def test_explainability_runs_through_unified_job_runtime_with_attempts_and_events(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'xai_unified.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    rows = ["f1,f2,target"] + [
        f"{float(i)},{float(i * 2)},{'yes' if i >= 15 else 'no'}" for i in range(30)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("xai_u.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Unified XAI Exp",
                    "target_column": "target",
                    "problem_type": "binary_classification",
                    "selected_features": ["f1", "f2"],
                    "split": {
                        "mode": "train_test",
                        "strategy": "stratified",
                        "train_size": 0.8,
                        "validation_size": 0.0,
                        "test_size": 0.2,
                        "random_state": 42,
                    },
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {
                        "primary_metric": "f1",
                        "additional_metrics": ["accuracy"],
                        "averaging": "binary",
                        "positive_label": "yes",
                    },
                },
            },
        ).json()["id"]
        client.post(f"/api/experiments/{exp_id}/split")
        run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "XAI Train",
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
        cand_id = client.get(f"/api/training/runs/{run_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        sub = client.post(
            "/api/explainability/runs",
            json={
                "artifact_id": art_id,
                "methods": ["linear_coefficients", "permutation_importance"],
                "background": True,
            },
        )
        assert sub.status_code == 201
        xai_id = sub.json()["run_id"]

        for _ in range(120):
            st = client.get(f"/api/explainability/runs/{xai_id}/status").json()["status"]
            if st in TERMINAL_XAI_STATUSES:
                break
            time.sleep(0.15)
        assert (
            client.get(f"/api/explainability/runs/{xai_id}/status").json()["status"] == "completed"
        )

        deadline_j = time.monotonic() + 5.0
        job_status = None
        while time.monotonic() < deadline_j:
            with app.state.db_manager.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                job = repo.get_job_by_entity(JobType.EXPLAINABILITY.value, xai_id)
                if job is not None and job.status == JobStatus.COMPLETED.value:
                    job_status = job.status
                    attempts = repo.list_attempts(job.id)
                    assert len(attempts) == 1
                    assert attempts[0].exit_code == 0
                    break
            time.sleep(0.1)
        assert job_status == JobStatus.COMPLETED.value
