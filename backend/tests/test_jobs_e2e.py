"""Steps 33-34 end-to-end verification of Unified Job Management across classification & regression."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.jobs.models import JobStatus, JobSubmissionSpec, JobType
from app.main import create_app
from app.ml_engine.evaluation.common import TERMINAL_EVALUATION_STATUSES
from app.ml_engine.optimization.common import TERMINAL_OPTIMIZATION_STATUSES
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.repositories.job_repository import SQLAlchemyJobRepository
from app.services.explainability_executor import TERMINAL_XAI_STATUSES


def test_end_to_end_unified_jobs_across_all_workloads_and_restart_persistence(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'e2e_m11.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)

    cls_rows = ["x1,x2,label"] + [
        f"{float(i) * 0.2:.2f},{float((i % 7) * 0.5):.2f},{'yes' if i >= 30 else 'no'}"
        for i in range(60)
    ]
    reg_rows = ["f1,f2,price"] + [
        f"{i * 0.25:.2f},{(i % 5) * 0.6:.2f},{12.0 + 2.5 * (i * 0.25) - (i % 5) * 0.4:.3f}"
        for i in range(60)
    ]

    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Classification workflow: upload -> experiment -> split -> training -> refit -> held-out eval -> XAI
        ds_cls = client.post(
            "/api/datasets/upload",
            files={"file": ("e2e_cls.csv", ("\n".join(cls_rows) + "\n").encode(), "text/csv")},
        ).json()
        exp_cls = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_cls["id"],
                "config": {
                    "name": "E2E Cls",
                    "target_column": "label",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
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
        ).json()
        client.post(f"/api/experiments/{exp_cls['id']}/split")

        tr_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_cls["id"],
                "config": {
                    "name": "E2E Train Cls",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]
        for _ in range(120):
            if (
                client.get(f"/api/training/runs/{tr_id}/status").json()["status"]
                in TERMINAL_RUN_STATUSES
            ):
                break
            time.sleep(0.15)
        assert client.get(f"/api/training/runs/{tr_id}/status").json()["status"] == "completed"

        cand_id = client.get(f"/api/training/runs/{tr_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{tr_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        ev_id = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        ).json()["id"]
        for _ in range(120):
            if (
                client.get(f"/api/evaluations/{ev_id}/status").json()["status"]
                in TERMINAL_EVALUATION_STATUSES
            ):
                break
            time.sleep(0.15)
        assert client.get(f"/api/evaluations/{ev_id}/status").json()["status"] == "completed"

        xai_id = client.post(
            "/api/explainability/runs",
            json={
                "artifact_id": art_id,
                "methods": ["linear_coefficients"],
                "background": True,
            },
        ).json()["run_id"]
        for _ in range(120):
            if (
                client.get(f"/api/explainability/runs/{xai_id}/status").json()["status"]
                in TERMINAL_XAI_STATUSES
            ):
                break
            time.sleep(0.15)
        assert (
            client.get(f"/api/explainability/runs/{xai_id}/status").json()["status"] == "completed"
        )

        # 2. Regression optimization workflow
        ds_reg = client.post(
            "/api/datasets/upload",
            files={"file": ("e2e_reg.csv", ("\n".join(reg_rows) + "\n").encode(), "text/csv")},
        ).json()
        exp_reg = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_reg["id"],
                "config": {
                    "name": "E2E Reg",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["f1", "f2"],
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["r2"],
                        "averaging": None,
                    },
                },
            },
        ).json()
        client.post(f"/api/experiments/{exp_reg['id']}/split")

        opt_id = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp_reg["id"],
                "config": {
                    "name": "E2E Opt Reg",
                    "profile": "custom",
                    "method": "random_search",
                    "model_ids": ["ridge_regressor"],
                    "include_baseline": False,
                    "include_default_reference": False,
                    "max_trials": 2,
                    "max_trials_per_model": 2,
                },
            },
        ).json()["id"]
        for _ in range(120):
            if (
                client.get(f"/api/optimization/runs/{opt_id}/status").json()["status"]
                in TERMINAL_OPTIMIZATION_STATUSES
            ):
                break
            time.sleep(0.15)
        assert client.get(f"/api/optimization/runs/{opt_id}/status").json()["status"] == "completed"

        # 3. Verify all 4 workload types appear in Job Center API + system resources/queue/settings
        deadline_all = time.monotonic() + 8.0
        seen_types: set[str] = set()
        while time.monotonic() < deadline_all:
            items = client.get("/api/jobs", params={"limit": 50}).json()["items"]
            completed_items = [j for j in items if j["status"] == "completed"]
            seen_types = {j["job_type"] for j in completed_items}
            if {"training", "evaluation", "explainability", "optimization"}.issubset(seen_types):
                break
            time.sleep(0.1)
        assert {"training", "evaluation", "explainability", "optimization"}.issubset(seen_types)

        # Held-out evaluation job cannot be retried via API (409)
        eval_jobs = client.get("/api/jobs", params={"job_type": "evaluation"}).json()["items"]
        assert len(eval_jobs) == 1
        assert client.post(f"/api/jobs/{eval_jobs[0]['id']}/retry").status_code == 409

        # Cancel queued job & retry transient failure via API
        app.state.unified_job_runtime.scheduler.stop_dispatching()
        q_cancel, _ = app.state.unified_job_runtime.queue.enqueue(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION, display_name="Cancel Me", entity_id="e2e-c1"
            )
        )
        assert client.post(f"/api/jobs/{q_cancel}/cancel").json()["status"] == "cancelled"

        q_retry, _ = app.state.unified_job_runtime.queue.enqueue(
            JobSubmissionSpec(
                job_type=JobType.REPORT_GENERATION, display_name="Retry Me", entity_id="e2e-r1"
            )
        )
        with app.state.db_manager.session_scope() as session:
            repo = SQLAlchemyJobRepository(session)
            rj = repo.get_job(q_retry)
            assert rj is not None
            repo.update_job_fields(
                rj,
                status=JobStatus.FAILED.value,
                error_code="TRANSIENT_DATABASE_LOCK",
                error_message="database is locked",
            )
        assert client.post(f"/api/jobs/{q_retry}/retry").json()["status"] == "queued"

        assert client.get("/api/system/resources").status_code == 200
        assert client.get("/api/system/workers").status_code == 200
        assert client.get("/api/system/queue").status_code == 200
        assert client.get("/api/system/settings").status_code == 200
        assert client.post("/api/system/maintenance/cleanup").status_code == 200

    # 4. Simulated application restart -> verify full persistent history & preserved queued job
    app_restarted = create_app(settings)
    with TestClient(app_restarted) as client2:
        listed = client2.get("/api/jobs", params={"limit": 50}).json()
        assert listed["total"] >= 6
        # Wait for the retried report_generation job to complete after restart!
        deadline_r = time.monotonic() + 15.0
        while time.monotonic() < deadline_r:
            if client2.get(f"/api/jobs/{q_retry}/status").json()["status"] == "completed":
                break
            time.sleep(0.1)
        assert client2.get(f"/api/jobs/{q_retry}/status").json()["status"] == "completed"
        # Original evaluation & training artifacts remain intact
        assert client2.get(f"/api/evaluations/{ev_id}").status_code == 200
        assert client2.get(f"/api/training/runs/{tr_id}/results").status_code == 200
