"""Step 23: Alembic migration 0007 and persistence tests for ExplainabilityRun."""

from pathlib import Path
import time

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def test_alembic_0007_upgrade_and_downgrade_and_xai_restart_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "xai_persist.db"
    db_url = f"sqlite:///{db_file}"

    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    eng = create_engine(db_url)
    assert "explainability_runs" in inspect(eng).get_table_names()

    command.downgrade(cfg, "0006_create_evaluation_tables")
    assert "explainability_runs" not in inspect(eng).get_table_names()

    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)

    rows = ["f1,f2,target"] + [
        f"{float(i)},{float(i * 2)},{'yes' if i >= 15 else 'no'}" for i in range(30)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    app1 = create_app(settings)
    with TestClient(app1) as client1:
        ds_id = client1.post(
            "/api/datasets/upload", files={"file": ("p.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client1.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Persist Exp",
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
        client1.post(f"/api/experiments/{exp_id}/split")
        run_id = client1.post(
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
                client1.get(f"/api/training/runs/{run_id}/status").json()["status"]
                in TERMINAL_RUN_STATUSES
            ):
                break
            time.sleep(0.15)
        cand_id = client1.get(f"/api/training/runs/{run_id}/results").json()["candidates"][0]["id"]
        art_id = client1.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        xai_res = client1.post(
            "/api/explainability/runs",
            json={"artifact_id": art_id, "methods": ["linear_coefficients"]},
        )
        assert xai_res.status_code == 201
        xai_id = xai_res.json()["run_id"]

    # Simulated application restart: new app instance reads persisted XAI run & SHA-256 blob
    app2 = create_app(settings)
    with TestClient(app2) as client2:
        listed = client2.get(f"/api/explainability/runs?artifact_id={art_id}")
        assert listed.status_code == 200
        assert listed.json()["pagination"]["total"] == 1
        assert client2.get(f"/api/explainability/runs/{xai_id}").status_code == 200
        assert client2.get(f"/api/explainability/runs/{xai_id}/importance").status_code == 200
        exp_res = client2.get(f"/api/explainability/runs/{xai_id}/export?format=csv")
        assert exp_res.status_code == 200
