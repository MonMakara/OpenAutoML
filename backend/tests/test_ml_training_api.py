"""Step 17 integration tests: All 10 Classification Training REST API endpoints."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


@pytest.fixture()
def train_client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'train_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir


def test_classification_training_api_full_flow_and_validation(
    train_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = train_client

    # 1. Model registry catalog
    cat_res = client.get("/api/ml/classification/models")
    assert cat_res.status_code == 200
    cat = cat_res.json()
    assert len(cat["models"]) == 14  # 11 core + 3 optional
    assert len(cat["profiles"]) == 4

    # Upload binary classification CSV
    rows = ["x1,x2,cat,label"]
    for i in range(60):
        rows.append(
            f"{i * 0.2:.2f},{(i % 5) * 1.1:.2f},{'A' if i % 2 == 0 else 'B'},{'yes' if i % 3 == 0 else 'no'}"
        )
    ds = client.post(
        "/api/datasets/upload",
        files={"file": ("cls_api.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
    ).json()

    # Create classification experiment
    exp = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds["id"],
            "config": {
                "name": "API Cls Exp",
                "target_column": "label",
                "problem_type": "binary_classification",
                "selected_features": ["x1", "x2", "cat"],
                "cross_validation": {
                    "enabled": True,
                    "strategy": "stratified_kfold",
                    "n_splits": 3,
                },
                "metrics": {"primary_metric": "f1", "averaging": "binary", "positive_label": "yes"},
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
                "candidates": [
                    {"model_id": "logistic_regression", "hyperparameters": {"bad_param": 1}}
                ],
            },
        },
    )
    assert bad_hp.status_code == 422

    # Reject unavailable optional model cleanly
    bad_opt = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Optional Missing",
                "profile": "custom",
                "candidates": [{"model_id": "xgb_classifier"}],
            },
        },
    )
    assert bad_opt.status_code == 422

    # 2. Submit valid non-blocking training run
    sub_res = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Fast API Run",
                "profile": "custom",
                "include_baseline": True,
                "candidates": [
                    {"model_id": "logistic_regression"},
                    {"model_id": "decision_tree_classifier", "hyperparameters": {"max_depth": 4}},
                ],
            },
        },
    )
    assert sub_res.status_code == 201
    run_id = sub_res.json()["id"]

    # 3. Poll status until terminal (verify API stays responsive with /api/health too!)
    assert client.get("/api/health").status_code == 200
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

    # 4. List runs & get detail
    list_res = client.get(f"/api/training/runs?experiment_id={exp['id']}")
    assert list_res.status_code == 200
    assert list_res.json()["pagination"]["total"] == 1

    det_res = client.get(f"/api/training/runs/{run_id}")
    assert det_res.status_code == 200
    assert det_res.json()["completed_candidates"] == 3

    # 5. Get ranked results & candidates
    res_data = client.get(f"/api/training/runs/{run_id}/results").json()
    assert res_data["evaluation_source"] == "cross_validation"
    assert res_data["comparison"]["eligible_count"] == 3
    assert len(res_data["candidates"]) == 3

    cands = client.get(f"/api/training/runs/{run_id}/candidates").json()
    assert len(cands) == 3
    non_base = next(c for c in cands if not c["is_baseline"])
    cand_detail = client.get(f"/api/training/runs/{run_id}/candidates/{non_base['id']}").json()
    assert len(cand_detail["fold_results"]) == 3

    # 6. Refit selected candidate & confirm trusted artifact without path/storage_key leakage
    refit_res = client.post(
        f"/api/training/runs/{run_id}/refit",
        json={"candidate_id": non_base["id"], "include_validation_in_refit": False},
    )
    assert refit_res.status_code == 201
    art = refit_res.json()
    assert art["size_bytes"] > 0
    assert art["refit_partitions_used"] == ["train"]
    assert "storage_key" not in art
    assert str(storage_dir) not in refit_res.text

    # 7. Cancel on completed run is idempotent & safe
    cancel_res = client.post(f"/api/training/runs/{run_id}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "completed"


def test_training_api_rejects_cross_task_classifier_on_regression_experiment(
    train_client: tuple[TestClient, Path],
) -> None:
    client, _ = train_client
    rows = ["x1,price"] + [f"{i},{100.0 + i * 2.5}" for i in range(40)]
    ds = client.post(
        "/api/datasets/upload",
        files={"file": ("reg.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
    ).json()
    exp = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds["id"],
            "config": {
                "name": "Reg Exp",
                "target_column": "price",
                "problem_type": "regression",
                "selected_features": ["x1"],
                "split": {
                    "mode": "train_test",
                    "strategy": "random",
                    "train_size": 0.8,
                    "test_size": 0.2,
                },
                "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                "metrics": {"primary_metric": "rmse", "additional_metrics": [], "averaging": None},
            },
        },
    ).json()
    res = client.post(
        "/api/training/runs",
        json={
            "experiment_id": exp["id"],
            "config": {
                "name": "Should Reject Classifier",
                "profile": "custom",
                "candidates": [{"model_id": "logistic_regression"}],
            },
        },
    )
    assert res.status_code == 422
    assert "classification" in res.text.lower() or "regression" in res.text.lower()
