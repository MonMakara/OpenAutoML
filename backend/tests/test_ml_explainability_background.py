"""Step 24: Background XAI execution, status polling, cancellation, and recovery tests."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES
from app.models.explainability import ExplainabilityRun
from app.repositories.explainability_repository import SQLAlchemyExplainabilityRepository
from app.services.explainability_executor import TERMINAL_XAI_STATUSES


def test_background_xai_execution_polling_and_startup_recovery(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'xai_bg.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)

    rows = ["f1,f2,target"] + [
        f"{float(i)},{float(i * 2)},{'yes' if i >= 15 else 'no'}" for i in range(30)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("bg.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "BG XAI Exp",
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
                    "name": "Train",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]
        for _ in range(100):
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

        # Submit background XAI run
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

        final_st = None
        for _ in range(120):
            st = client.get(f"/api/explainability/runs/{xai_id}/status").json()
            if st["status"] in TERMINAL_XAI_STATUSES:
                final_st = st
                break
            time.sleep(0.2)
        assert final_st is not None and final_st["status"] == "completed"
        assert client.get(f"/api/explainability/runs/{xai_id}/importance").status_code == 200

        # Insert a stale `running` record with dead PID and verify startup recovery marks it interrupted
        with app.state.db_manager.session_scope() as session:
            stale = ExplainabilityRun(
                id="stale-xai-1",
                dataset_id=ds_id,
                experiment_id=exp_id,
                artifact_id=art_id,
                artifact_source="training",
                model_id="logistic_regression",
                model_display_name="Logistic Regression",
                problem_type="binary_classification",
                split_id="s1",
                status="running",
                worker_pid=999999,
            )
            SQLAlchemyExplainabilityRepository(session).create(stale)

    app2 = create_app(settings)
    with TestClient(app2) as client2:
        st_rec = client2.get("/api/explainability/runs/stale-xai-1/status").json()
        assert st_rec["status"] == "interrupted"
