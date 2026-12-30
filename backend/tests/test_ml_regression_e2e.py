"""Steps 25-26: Complete End-to-End Regression Workflow + Classification Coexistence & Restart."""

import hashlib
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def _poll_until_terminal(client: TestClient, run_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/training/runs/{run_id}/status")
        assert res.status_code == 200
        last = res.json()
        if last["status"] in TERMINAL_RUN_STATUSES:
            return last
        time.sleep(0.15)
    return last


def test_full_end_to_end_regression_workflow_coexistence_and_restart_persistence(
    tmp_path: Path,
) -> None:
    """Verify upload -> preview -> EDA -> prep -> experiment -> split -> train -> diagnostics -> refit -> restart."""
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'e2e_m7.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    # 1. Build deterministic regression CSV & compute original SHA-256
    reg_lines = ["area_sqft,rooms,neighborhood,price"]
    for i in range(80):
        area = 800.0 + i * 25.0
        rooms = 2 + (i % 4)
        hood = ["downtown", "suburb", "hillside"][i % 3]
        hood_bonus = {"downtown": 45.0, "suburb": 15.0, "hillside": 70.0}[hood]
        price = 80.0 + 0.18 * area + 12.0 * rooms + hood_bonus + ((i % 5) - 2) * 3.0
        reg_lines.append(f"{area:.1f},{rooms},{hood},{price:.2f}")
    reg_bytes = ("\n".join(reg_lines) + "\n").encode("utf-8")
    expected_reg_sha = hashlib.sha256(reg_bytes).hexdigest()

    cls_lines = ["f1,f2,label"] + [
        f"{i * 0.3:.2f},{(i % 6) * 0.5:.2f},{'yes' if i % 2 == 0 else 'no'}" for i in range(60)
    ]
    cls_bytes = ("\n".join(cls_lines) + "\n").encode("utf-8")

    # Phase 1: Full workflow on App Instance #1
    app1 = create_app(settings)
    with TestClient(app1, raise_server_exceptions=False) as client:
        # Upload, preview, basic analysis, EDA
        ds_reg = client.post(
            "/api/datasets/upload",
            files={"file": ("houses.csv", reg_bytes, "text/csv")},
        )
        assert ds_reg.status_code == 201
        ds_reg_id = ds_reg.json()["id"]
        assert ds_reg.json()["sha256_checksum"] == expected_reg_sha

        assert (
            client.get(f"/api/datasets/{ds_reg_id}/preview?page=1&page_size=10").status_code == 200
        )
        assert client.get(f"/api/datasets/{ds_reg_id}/analysis").status_code == 200
        assert client.get(f"/api/datasets/{ds_reg_id}/eda/overview").status_code == 200

        # Save M4 preprocessing config
        prep_res = client.post(
            f"/api/datasets/{ds_reg_id}/preprocessing/configurations",
            json={
                "config": {
                    "name": "House Scaling Prep",
                    "target_column": "price",
                    "steps": [
                        {
                            "id": "ohe",
                            "category": "encoding",
                            "operation": "one_hot_encode",
                            "columns": ["neighborhood"],
                            "params": {"handle_unknown": "ignore"},
                        },
                        {
                            "id": "scl",
                            "category": "scaling",
                            "operation": "standard_scale",
                            "columns": ["area_sqft", "rooms"],
                            "params": {},
                        },
                    ],
                }
            },
        )
        assert prep_res.status_code == 201
        prep_id = prep_res.json()["id"]

        # Create M5 regression experiment + split + readiness check
        exp_reg = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_reg_id,
                "config": {
                    "name": "House Price Regression",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["area_sqft", "rooms", "neighborhood"],
                    "preprocessing_config_id": prep_id,
                    "split": {
                        "mode": "train_test",
                        "strategy": "random",
                        "train_size": 0.8,
                        "test_size": 0.2,
                        "random_state": 42,
                    },
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["mae", "mse", "r2", "mape", "smape"],
                        "averaging": None,
                    },
                },
            },
        )
        assert exp_reg.status_code == 201
        exp_reg_id = exp_reg.json()["id"]

        split_res = client.post(f"/api/experiments/{exp_reg_id}/split")
        assert split_res.status_code == 201
        assert split_res.json()["test_count"] == 16

        ready_res = client.post(f"/api/experiments/{exp_reg_id}/validate")
        assert ready_res.status_code == 200
        assert ready_res.json()["ready_for_training"] is True

        # Discover regression models & submit multi-model fast profile + baseline
        cat_res = client.get("/api/ml/regression/models")
        assert cat_res.status_code == 200
        assert len(cat_res.json()["models"]) == 17

        sub_reg = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_reg_id,
                "config": {
                    "name": "E2E Housing Fast Run",
                    "profile": "fast",
                    "include_baseline": True,
                    "baseline_strategy": "mean",
                },
            },
        )
        assert sub_reg.status_code == 201
        reg_run_id = sub_reg.json()["id"]

        reg_status = _poll_until_terminal(client, reg_run_id)
        assert reg_status["status"] == "completed"

        # Inspect regression results & residual diagnostics
        reg_results = client.get(f"/api/training/runs/{reg_run_id}/results").json()
        assert reg_results["problem_type"] == "regression"
        assert reg_results["primary_metric"] == "rmse"
        assert reg_results["comparison"]["direction"] == "minimize"
        assert reg_results["comparison"]["top_model_beats_baseline"] is True
        best_reg = next(c for c in reg_results["candidates"] if c["rank"] == 1)
        assert best_reg["aggregated_metrics"]["r2"]["mean"] > 0.90
        assert best_reg["diagnostics"]["available"] is True
        assert best_reg["diagnostics"]["original_observation_count"] == 64

        # Refit best regressor on development data only (16 held-out test rows untouched)
        refit_res = client.post(
            f"/api/training/runs/{reg_run_id}/refit",
            json={"candidate_id": best_reg["id"], "include_validation_in_refit": False},
        )
        assert refit_res.status_code == 201
        reg_art_id = refit_res.json()["id"]
        assert refit_res.json()["held_out_test_row_count"] == 16
        assert refit_res.json()["refit_row_count"] == 64

        # Also run a classification workflow in the same instance to confirm coexistence
        ds_cls = client.post(
            "/api/datasets/upload",
            files={"file": ("cls_coexist.csv", cls_bytes, "text/csv")},
        ).json()
        exp_cls = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_cls["id"],
                "config": {
                    "name": "Coexist Cls",
                    "target_column": "label",
                    "problem_type": "binary_classification",
                    "selected_features": ["f1", "f2"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {
                        "primary_metric": "f1",
                        "averaging": "binary",
                        "positive_label": "yes",
                    },
                },
            },
        ).json()
        sub_cls = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_cls["id"],
                "config": {
                    "name": "E2E Cls Coexist",
                    "profile": "custom",
                    "include_baseline": True,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        )
        assert sub_cls.status_code == 201
        cls_run_id = sub_cls.json()["id"]
        assert _poll_until_terminal(client, cls_run_id)["status"] == "completed"

    # Phase 2: Simulated Application Restart (fresh FastAPI app on same DB & storage)
    app2 = create_app(settings)
    with TestClient(app2, raise_server_exceptions=False) as client2:
        # Both runs persist cleanly and filter accurately
        all_runs = client2.get("/api/training/runs").json()
        assert all_runs["pagination"]["total"] == 2

        only_reg = client2.get("/api/training/runs?problem_type=regression").json()
        assert only_reg["pagination"]["total"] == 1
        assert only_reg["items"][0]["id"] == reg_run_id

        only_cls = client2.get("/api/training/runs?problem_type=binary_classification").json()
        assert only_cls["pagination"]["total"] == 1
        assert only_cls["items"][0]["id"] == cls_run_id

        # Reload regression results, diagnostics & artifact after restart
        reloaded_reg = client2.get(f"/api/training/runs/{reg_run_id}/results").json()
        assert reloaded_reg["status"] == "completed"
        assert any(a["id"] == reg_art_id for a in reloaded_reg["artifacts"])
        best_after = next(c for c in reloaded_reg["candidates"] if c["rank"] == 1)
        assert best_after["diagnostics"]["available"] is True

        # Original uploaded dataset remains 100% unchanged byte-for-byte
        dl = client2.get(f"/api/datasets/{ds_reg_id}/download")
        assert dl.status_code == 200
        assert hashlib.sha256(dl.content).hexdigest() == expected_reg_sha
