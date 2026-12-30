"""Step 17 integration tests: All 14 Hyperparameter Optimization REST API endpoints."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.optimization.common import TERMINAL_OPTIMIZATION_STATUSES
from app.ml_engine.optimization.optuna_strategy import is_optuna_available


@pytest.fixture()
def opt_client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'opt_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir


def test_optimization_api_full_lifecycle_export_import_and_validation(
    opt_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = opt_client

    # 1. Optimization methods catalog & model search space
    methods_res = client.get("/api/ml/optimization/methods")
    assert methods_res.status_code == 200
    methods_payload = methods_res.json()
    assert len(methods_payload["methods"]) == 3
    assert "classification" in methods_payload["profiles"]
    assert "regression" in methods_payload["profiles"]

    sp_res = client.get("/api/ml/models/ridge_regressor/search-space")
    assert sp_res.status_code == 200
    assert sp_res.json()["model_id"] == "ridge_regressor"
    assert sp_res.json()["default_grid_combinations"] == 5

    # Reject invalid model search space
    assert client.get("/api/ml/models/os.system/search-space").status_code == 422

    # Upload regression CSV & create experiment
    rows = ["x1,x2,price"] + [
        f"{i * 0.25:.2f},{(i % 6) * 0.7:.2f},{20.0 + 4.0 * (i * 0.25) - (i % 6) * 0.6:.3f}"
        for i in range(60)
    ]
    ds = client.post(
        "/api/datasets/upload",
        files={"file": ("opt_reg.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
    ).json()
    exp = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds["id"],
            "config": {
                "name": "API Opt Reg",
                "target_column": "price",
                "problem_type": "regression",
                "selected_features": ["x1", "x2"],
                "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                "metrics": {
                    "primary_metric": "rmse",
                    "additional_metrics": ["mae", "r2"],
                    "averaging": None,
                },
            },
        },
    ).json()

    # Reject unavailable Optuna cleanly when not installed
    if not is_optuna_available():
        opt_reject = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp["id"],
                "config": {
                    "name": "Optuna Missing",
                    "profile": "custom",
                    "method": "optuna_tpe",
                    "model_ids": ["ridge_regressor"],
                },
            },
        )
        assert opt_reject.status_code == 422
        assert "optuna" in opt_reject.text.lower()

    # Reject grid exceeding max_grid_combinations
    grid_reject = client.post(
        "/api/optimization/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Grid Too Big",
                "profile": "custom",
                "method": "grid_search",
                "model_ids": ["ridge_regressor"],
                "max_grid_combinations": 2,
            },
        },
    )
    assert grid_reject.status_code == 422

    # 2. Submit valid Grid Search run
    sub = client.post(
        "/api/optimization/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Ridge Grid Run",
                "profile": "custom",
                "method": "grid_search",
                "model_ids": ["ridge_regressor"],
                "include_baseline": True,
                "include_default_reference": True,
                "max_trials": 5,
                "max_trials_per_model": 5,
                "max_grid_combinations": 10,
            },
        },
    )
    assert sub.status_code == 201
    run_id = sub.json()["id"]

    # 3. Poll status until terminal
    deadline = time.monotonic() + 25.0
    st_data = {}
    while time.monotonic() < deadline:
        st_res = client.get(f"/api/optimization/runs/{run_id}/status")
        assert st_res.status_code == 200
        st_data = st_res.json()
        if st_data["status"] in TERMINAL_OPTIMIZATION_STATUSES:
            break
        time.sleep(0.15)
    assert st_data["status"] == "completed"

    # 4. List runs with filters & get detail/trials/results
    listed = client.get("/api/optimization/runs?problem_type=regression&method=grid_search")
    assert listed.status_code == 200
    assert listed.json()["pagination"]["total"] == 1

    trials_res = client.get(f"/api/optimization/runs/{run_id}/trials?model_id=ridge_regressor")
    assert trials_res.status_code == 200
    assert trials_res.json()["pagination"]["total"] >= 5

    results = client.get(f"/api/optimization/runs/{run_id}/results").json()
    assert results["ranking"]["direction"] == "minimize"
    assert results["ranking"]["best_beats_baseline"] is True
    best_id = results["best_trial_id"]
    assert best_id is not None

    trial_detail = client.get(f"/api/optimization/runs/{run_id}/trials/{best_id}").json()
    assert len(trial_detail["fold_results"]) == 3

    # 5. Refit best trial & confirm zero storage_key/path leakage
    refit_res = client.post(
        f"/api/optimization/runs/{run_id}/refit",
        json={"trial_id": best_id, "include_validation_in_refit": False},
    )
    assert refit_res.status_code == 201
    art = refit_res.json()
    assert art["size_bytes"] > 0
    assert art["metadata"]["optimization_run_id"] == run_id
    assert "storage_key" not in art
    assert str(storage_dir) not in refit_res.text

    # 6. Export JSON & CSV + validate portable config import
    exp_json = client.get(f"/api/optimization/runs/{run_id}/export?format=json")
    assert exp_json.status_code == 200
    portable = exp_json.json()["portable_config"]

    imp_res = client.post(
        "/api/optimization/configs/validate-import",
        json={"problem_type": portable["problem_type"], "config": portable["config"]},
    )
    assert imp_res.status_code == 200
    assert imp_res.json()["valid"] is True

    exp_csv = client.get(f"/api/optimization/runs/{run_id}/export?format=csv")
    assert exp_csv.status_code == 200
    assert "trial_number,rank,model_id" in exp_csv.text

    # 7. Idempotent cancel on completed run
    cancel_res = client.post(f"/api/optimization/runs/{run_id}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "completed"
