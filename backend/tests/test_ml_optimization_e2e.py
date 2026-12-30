"""Steps 27-28 End-to-End verification tests for Classification & Regression optimization (AML-080)."""

import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.models.optimization import OptimizationRun
from app.repositories.optimization_repository import SQLAlchemyOptimizationRepository


def _poll_opt_terminal(client: TestClient, run_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get(f"/api/optimization/runs/{run_id}/status").json()
        if st["status"] in {
            "completed",
            "partially_completed",
            "failed",
            "cancelled",
            "interrupted",
        }:
            return st
        time.sleep(0.15)
    raise TimeoutError(f"Optimization run {run_id} did not terminate within {timeout}s")


def _poll_train_terminal(client: TestClient, run_id: str, timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get(f"/api/training/runs/{run_id}/status").json()
        if st["status"] in {
            "completed",
            "partially_completed",
            "failed",
            "cancelled",
            "interrupted",
        }:
            return st
        time.sleep(0.15)
    raise TimeoutError(f"Training run {run_id} did not terminate within {timeout}s")


def test_e2e_classification_random_search_restart_and_standard_training_compat(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'e2e_cls.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    app1 = create_app(settings=settings)
    with TestClient(app1, raise_server_exceptions=False) as client:
        # 1. Upload dataset
        rng = np.random.default_rng(55)
        n = 80
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        y = (1.8 * x1 - 1.4 * x2 + rng.normal(0, 0.35, n) > 0).astype(int)
        df = pd.DataFrame({"x1": x1, "x2": x2, "churn": y})
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        up = client.post(
            "/api/datasets/upload",
            files={"file": ("churn_e2e.csv", buf.getvalue(), "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]
        orig_checksum = up.json()["sha256_checksum"]

        # 2. Verify EDA endpoint works on dataset
        eda = client.get(f"/api/datasets/{ds_id}/eda/overview")
        assert eda.status_code == 200

        # 3. Create classification experiment & generate split
        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "E2E Cls Experiment",
                    "target_column": "churn",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
                    "split": {"strategy": "stratified", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {"primary_metric": "f1"},
                },
            },
        )
        assert exp.status_code == 201, exp.text
        exp_id = exp.json()["id"]
        assert client.post(f"/api/experiments/{exp_id}/split").status_code == 201

        # 4. Run Random Search optimization
        opt_sub = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "E2E Cls Random Search",
                    "profile": "custom",
                    "method": "random_search",
                    "model_ids": ["logistic_regression", "decision_tree_classifier"],
                    "include_default_reference": True,
                    "include_baseline": True,
                    "max_trials": 8,
                    "max_trials_per_model": 3,
                    "random_state": 42,
                },
            },
        )
        assert opt_sub.status_code == 201, opt_sub.text
        opt_run_id = opt_sub.json()["id"]

        st = _poll_opt_terminal(client, opt_run_id)
        assert st["status"] == "completed"
        assert st["completed_trials"] >= 6

        # 5. Inspect results, trial detail, refit, and exports
        res = client.get(f"/api/optimization/runs/{opt_run_id}/results")
        assert res.status_code == 200
        res_data = res.json()
        assert res_data["direction"] == "maximize"
        assert res_data["best_trial_id"] is not None
        assert len(res_data["ranking"]["model_comparison"]) == 2
        assert res_data["ranking"]["selection_bias_note"]

        best_tid = res_data["best_trial_id"]
        td = client.get(f"/api/optimization/runs/{opt_run_id}/trials/{best_tid}")
        assert td.status_code == 200
        assert len(td.json()["fold_results"]) == 3

        refit = client.post(
            f"/api/optimization/runs/{opt_run_id}/refit",
            json={"trial_id": best_tid, "include_validation_in_refit": False},
        )
        assert refit.status_code == 201
        assert refit.json()["held_out_test_row_count"] == 16
        assert len(refit.json()["sha256_checksum"]) == 64

        exp_json = client.get(f"/api/optimization/runs/{opt_run_id}/export?format=json")
        assert exp_json.status_code == 200
        assert json.loads(exp_json.text)["optimization_run_id"] == opt_run_id
        assert (
            client.get(f"/api/optimization/runs/{opt_run_id}/export?format=csv").status_code == 200
        )

        # 6. Verify Standard Training (M6/M7) still works on the same experiment!
        tr_sub = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "Standard Training Compat Check",
                    "profile": "custom",
                    "include_baseline": True,
                    "candidates": [{"model_id": "logistic_regression", "hyperparameters": {}}],
                },
            },
        )
        assert tr_sub.status_code == 201, tr_sub.text
        tr_st = _poll_train_terminal(client, tr_sub.json()["id"])
        assert tr_st["status"] == "completed"

    # 7. Simulate full backend restart & verify persistence + dataset immutability
    app2 = create_app(settings=settings)
    with TestClient(app2, raise_server_exceptions=False) as client2:
        reloaded = client2.get(f"/api/optimization/runs/{opt_run_id}")
        assert reloaded.status_code == 200
        assert reloaded.json()["status"] == "completed"
        assert len(reloaded.json()["artifacts"]) == 1

        ds_after = client2.get(f"/api/datasets/{ds_id}")
        assert ds_after.status_code == 200
        assert ds_after.json()["sha256_checksum"] == orig_checksum


def test_e2e_regression_grid_search_recovery_and_continuation_resume(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'e2e_reg.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    app1 = create_app(settings=settings)
    with TestClient(app1, raise_server_exceptions=False) as client:
        rng = np.random.default_rng(66)
        n = 80
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        price = np.exp(2.0 + 0.5 * x1 - 0.3 * x2 + rng.normal(0, 0.08, n))
        df = pd.DataFrame({"x1": x1, "x2": x2, "price": price})
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        ds_id = client.post(
            "/api/datasets/upload",
            files={"file": ("price_e2e.csv", buf.getvalue(), "text/csv")},
        ).json()["id"]

        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "E2E Reg Experiment",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "split": {"strategy": "random", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["mae", "r2"],
                        "averaging": None,
                    },
                },
            },
        ).json()["id"]
        assert client.post(f"/api/experiments/{exp_id}/split").status_code == 201

        # 1. Complete Regression Grid Search with log1p target transform
        opt_sub = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "E2E Reg Grid Search",
                    "profile": "custom",
                    "method": "grid_search",
                    "model_ids": ["ridge_regressor"],
                    "search_spaces": {
                        "ridge_regressor": {"alpha": {"grid_values": [0.1, 1.0, 10.0]}}
                    },
                    "target_transform": {"method": "log1p"},
                    "include_default_reference": True,
                    "include_baseline": True,
                    "max_trials": 8,
                    "max_trials_per_model": 6,
                    "max_grid_combinations": 10,
                },
            },
        )
        assert opt_sub.status_code == 201, opt_sub.text
        run_id = opt_sub.json()["id"]
        st = _poll_opt_terminal(client, run_id)
        assert st["status"] == "completed"

        results = client.get(f"/api/optimization/runs/{run_id}/results").json()
        assert results["direction"] == "minimize"
        assert results["best_trial_id"] is not None

        refit = client.post(
            f"/api/optimization/runs/{run_id}/refit",
            json={"trial_id": results["best_trial_id"], "include_validation_in_refit": True},
        )
        assert refit.status_code == 201
        assert refit.json()["held_out_test_row_count"] == 16

    # 2. Simulate an interrupted run on DB after shutdown (e.g. crashed mid-run with budget left)
    with app1.state.db_manager.session_scope() as session:
        rec = session.get(OptimizationRun, run_id)
        assert rec is not None
        rec.status = "running"
        rec.worker_pid = None
        rec.max_trials = 10
        rec.completed_trials = 4

    # 3. Restart app -> startup recovery marks stale active run 'interrupted', then resume finishes it
    app2 = create_app(settings=settings)
    with TestClient(app2, raise_server_exceptions=False) as client2:
        with app2.state.db_manager.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rec2 = repo.get_run(run_id)
            assert rec2 is not None
            assert rec2.status == "interrupted"

        resumed = client2.post(f"/api/optimization/runs/{run_id}/resume")
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["resumed_count"] == 1
        assert resumed.json()["resume_note"]

        st2 = _poll_opt_terminal(client2, run_id)
        assert st2["status"] == "completed"
        assert st2["resumed_count"] == 1
