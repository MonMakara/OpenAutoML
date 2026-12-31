"""Step 21 integration tests: Evaluation jobs routed through UnifiedJobRuntime preserving M9 immutability."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.jobs.exceptions import JobRetryError
from app.jobs.models import JobStatus, JobType
from app.main import create_app
from app.ml_engine.evaluation.common import TERMINAL_EVALUATION_STATUSES
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_evaluation_background_job_preserves_held_out_immutability_and_blocks_retry(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'eval_unified.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    rows = ["f1,f2,target"] + [
        f"{float(i)},{float((i % 7) * 0.5)},{'yes' if i >= 30 else 'no'}" for i in range(60)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("ev.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Unified Eval Exp",
                    "target_column": "target",
                    "problem_type": "binary_classification",
                    "selected_features": ["f1", "f2"],
                    "split": {
                        "mode": "train_test",
                        "strategy": "stratified",
                        "train_size": 0.75,
                        "validation_size": 0.0,
                        "test_size": 0.25,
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
                    "name": "Eval Train",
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

        # Submit controlled held-out test evaluation (executes via UnifiedJobRuntime)
        ev_resp = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        )
        assert ev_resp.status_code == 201
        eval_id = ev_resp.json()["id"]

        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/evaluations/{eval_id}/status").json()["status"]
            if st in TERMINAL_EVALUATION_STATUSES:
                break
            time.sleep(0.15)
        assert client.get(f"/api/evaluations/{eval_id}/status").json()["status"] == "completed"

        # Wait for unified background job record to finalize
        deadline_j = time.monotonic() + 5.0
        job_id = None
        while time.monotonic() < deadline_j:
            with app.state.db_manager.session_scope() as session:
                job = SQLAlchemyJobRepository(session).get_job_by_entity(
                    JobType.EVALUATION.value, eval_id
                )
                if job is not None and job.status == JobStatus.COMPLETED.value:
                    job_id = job.id
                    break
            time.sleep(0.1)
        assert job_id is not None

        # Retrying or resuming a completed immutable held-out evaluation MUST be blocked!
        with pytest.raises(JobRetryError):
            app.state.unified_job_runtime.retry_job(job_id)
        with pytest.raises(JobRetryError):
            app.state.unified_job_runtime.resume_job(job_id)
