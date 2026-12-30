"""Tests for Milestone 7 Step 17: Task-aware Regression Training REST API endpoints."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


@pytest.fixture()
def reg_client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'reg_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir


def test_regression_training_api_full_flow_filters_and_validation(
    reg_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = reg_client

    # 1. Regression model registry catalog
    cat_res = client.get("/api/ml/regression/models")
    assert cat_res.status_code == 200
    cat = cat_res.json()
    assert len(cat["models"]) == 17  # 14 core + 3 optional
    assert len(cat["profiles"]) == 4
    assert len(cat["baseline_strategies"]) == 4
    assert len(cat["target_transforms"]) == 6

    # Upload regression CSV
    rows = ["x1,x2,cat,price"]
    for i in range(60):
        x1 = i * 0.25
        x2 = (i % 6) * 0.7
        cat_v = "urban" if i % 2 == 0 else "rural"
        price = 25.0 + 4.5 * x1 - 1.2 * x2 + (8.0 if cat_v == "urban" else 0.0)
        rows.append(f"{x1:.2f},{x2:.2f},{cat_v},{price:.3f}")
    ds = client.post(
        "/api/datasets/upload",
        files={"file": ("housing_api.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
    ).json()

    exp = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds["id"],
            "config": {
                "name": "API Reg Exp",
                "target_column": "price",
                "problem_type": "regression",
                "selected_features": ["x1", "x2", "cat"],
                "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                "metrics": {
                    "primary_metric": "rmse",
                    "additional_metrics": ["mae", "r2"],
                    "averaging": None,
                },
            },
        },
    ).json()

    # Reject invalid hyperparameter
    bad_hp = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Bad HP",
                "profile": "custom",
                "candidates": [{"model_id": "ridge_regressor", "hyperparameters": {"alpha": -5.0}}],
            },
        },
    )
    assert bad_hp.status_code == 422

    # Reject unavailable optional regressor cleanly
    bad_opt = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Missing Optional",
                "profile": "custom",
                "candidates": [{"model_id": "xgb_regressor"}],
            },
        },
    )
    assert bad_opt.status_code == 422

    # Submit valid regression training run with baseline + log1p target transform
    sub_res = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Regression API Run",
                "profile": "custom",
                "include_baseline": True,
                "baseline_strategy": "mean",
                "target_transform": {"method": "log1p"},
                "candidates": [
                    {"model_id": "ridge_regressor", "hyperparameters": {"alpha": 1.0}},
                    {"model_id": "decision_tree_regressor", "hyperparameters": {"max_depth": 5}},
                ],
            },
        },
    )
    assert sub_res.status_code == 201
    run_id = sub_res.json()["id"]

    # Poll status until terminal
    deadline = time.monotonic() + 25.0
    status_data = None
    while time.monotonic() < deadline:
        st_res = client.get(f"/api/training/runs/{run_id}/status")
        assert st_res.status_code == 200
        status_data = st_res.json()
        if status_data["status"] in TERMINAL_RUN_STATUSES:
            break
        time.sleep(0.15)
    assert status_data is not None and status_data["status"] == "completed"

    # List runs with problem_type & status filters
    reg_list = client.get("/api/training/runs?problem_type=regression&status=completed")
    assert reg_list.status_code == 200
    assert reg_list.json()["pagination"]["total"] == 1

    cls_list = client.get("/api/training/runs?problem_type=binary_classification")
    assert cls_list.status_code == 200
    assert cls_list.json()["pagination"]["total"] == 0

    bad_filter = client.get("/api/training/runs?problem_type=clustering")
    assert bad_filter.status_code == 422

    # Inspect results & diagnostics
    res_data = client.get(f"/api/training/runs/{run_id}/results").json()
    assert res_data["problem_type"] == "regression"
    assert res_data["primary_metric"] == "rmse"
    assert res_data["comparison"]["direction"] == "minimize"
    assert res_data["comparison"]["top_model_beats_baseline"] is True
    assert len(res_data["candidates"]) == 3

    best_cand = next(c for c in res_data["candidates"] if c["rank"] == 1)
    assert not best_cand["is_baseline"]
    assert best_cand["target_transform_method"] == "log1p"
    assert best_cand["target_metadata"]["target_column"] == "price"
    assert best_cand["diagnostics"]["available"] is True
    assert len(best_cand["diagnostics"]["actual_vs_predicted"]) > 0
    assert len(best_cand["diagnostics"]["residual_vs_predicted"]) > 0
    assert len(best_cand["diagnostics"]["residual_histogram"]) >= 1

    # Refit selected regression candidate & verify safe artifact response
    refit_res = client.post(
        f"/api/training/runs/{run_id}/refit",
        json={"candidate_id": best_cand["id"], "include_validation_in_refit": False},
    )
    assert refit_res.status_code == 201
    art = refit_res.json()
    assert art["size_bytes"] > 0
    assert art["metadata"]["task_family"] == "regression"
    assert art["metadata"]["target_transform_method"] == "log1p"
    assert "storage_key" not in art
    assert str(storage_dir) not in refit_res.text
