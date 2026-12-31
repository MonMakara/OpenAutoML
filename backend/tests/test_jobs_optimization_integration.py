"""Step 20 integration tests: Optimization workloads routed through UnifiedJobRuntime (AML-110)."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobType
from app.jobs.resume import ResumeCapability
from app.main import create_app
from app.ml_engine.optimization.common import TERMINAL_OPTIMIZATION_STATUSES
from app.repositories.job_repository import SQLAlchemyJobRepository


def test_optimization_runs_through_unified_job_runtime_with_queueing(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'opt_unified.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    rows = ["x1,x2,price"] + [
        f"{i * 0.25:.2f},{(i % 5) * 0.6:.2f},{15.0 + 3.5 * (i * 0.25) - (i % 5) * 0.5:.3f}"
        for i in range(60)
    ]
    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload",
            files={"file": ("opt_u.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
        ).json()
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "Unified Opt Exp",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["r2"],
                        "averaging": None,
                    },
                },
            },
        ).json()
        client.post(f"/api/experiments/{exp['id']}/split")

        run_ids = []
        for idx in range(2):
            resp = client.post(
                "/api/optimization/runs",
                json={
                    "experiment_id": exp["id"],
                    "config": {
                        "name": f"Unified Opt {idx + 1}",
                        "profile": "custom",
                        "method": "random_search",
                        "model_ids": ["ridge_regressor"],
                        "include_baseline": True,
                        "include_default_reference": False,
                        "max_trials": 2,
                        "max_trials_per_model": 2,
                    },
                },
            )
            assert resp.status_code == 201
            run_ids.append(resp.json()["id"])

        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline:
            statuses = [
                client.get(f"/api/optimization/runs/{rid}/status").json()["status"]
                for rid in run_ids
            ]
            if all(st in TERMINAL_OPTIMIZATION_STATUSES for st in statuses):
                break
            time.sleep(0.15)

        for rid in run_ids:
            assert (
                client.get(f"/api/optimization/runs/{rid}/status").json()["status"] == "completed"
            )

        deadline_jobs = time.monotonic() + 5.0
        while time.monotonic() < deadline_jobs:
            with app.state.db_manager.session_scope() as session:
                repo = SQLAlchemyJobRepository(session)
                jobs = [repo.get_job_by_entity(JobType.OPTIMIZATION.value, rid) for rid in run_ids]
                if all(j is not None and j.status == JobStatus.COMPLETED.value for j in jobs):
                    break
            time.sleep(0.1)

        with app.state.db_manager.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            for rid in run_ids:
                job = repo.get_job_by_entity(JobType.OPTIMIZATION.value, rid)
                assert job is not None
                assert job.status == JobStatus.COMPLETED.value
                assert (
                    job.resume_capability
                    == ResumeCapability.CONTINUATION_FROM_COMPLETED_UNITS.value
                )
