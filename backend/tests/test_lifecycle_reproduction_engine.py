"""Tests for controlled experiment reproduction engine via M11 UnifiedJobRuntime (AML-120)."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.lifecycle.reproduction_engine import ExperimentReproductionService
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def test_controlled_reproduction_executes_via_job_manager_and_verifies_numerically(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'repro_eng.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings)

    rows = ["x1,x2,y"] + [
        f"{i * 0.2:.2f},{(i % 5) * 0.4:.2f},{1 if i >= 30 else 0}" for i in range(60)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload", files={"file": ("repro.csv", csv_bytes, "text/csv")}
        ).json()
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "Repro Exp",
                    "target_column": "y",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {"primary_metric": "accuracy"},
                },
            },
        ).json()
        client.post(f"/api/experiments/{exp['id']}/split")
        ref_run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp["id"],
                "config": {
                    "name": "Reference LR",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]

        for _ in range(120):
            if (
                client.get(f"/api/training/runs/{ref_run_id}/status").json()["status"]
                in TERMINAL_RUN_STATUSES
            ):
                break
            time.sleep(0.15)
        assert client.get(f"/api/training/runs/{ref_run_id}/status").json()["status"] == "completed"

        repro_svc = ExperimentReproductionService(
            db_manager=app.state.db_manager,
            storage_service=app.state.storage_service,
            training_executor=app.state.training_executor,
            optimization_executor=app.state.optimization_executor,
        )
        pre = repro_svc.preflight_check(reference_run_type="training", reference_run_id=ref_run_id)
        assert pre["ready"] is True

        repro = repro_svc.start_reproduction(
            reference_run_type="training",
            reference_run_id=ref_run_id,
            mode="reproduce_configuration",
        )
        assert repro["reproduced_run_id"] != ref_run_id
        assert repro["background_job_id"] is not None

        # Wait for reproduced training run to finish
        for _ in range(120):
            st = client.get(f"/api/training/runs/{repro['reproduced_run_id']}/status").json()[
                "status"
            ]
            if st in TERMINAL_RUN_STATUSES:
                break
            time.sleep(0.15)

        verified = repro_svc.get_reproduction(repro["id"], auto_verify=True)
        assert verified["status"] == "completed"
        assert verified["verification_status"] == "numerically_consistent"
        # Reference run remained completely untouched
        assert client.get(f"/api/training/runs/{ref_run_id}/status").json()["status"] == "completed"
