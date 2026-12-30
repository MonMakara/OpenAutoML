"""Integration tests for ML Experiment Configuration, Splitting, Snapshot & Catalog APIs."""

from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


@pytest.fixture()
def exp_client(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'exp_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _upload_classification_csv(client: TestClient) -> str:
    rows = ["age,income,city,churn"]
    for i in range(40):
        city = ["Austin", "Denver", "Boston"][i % 3]
        churn = "yes" if i % 4 == 0 else "no"
        rows.append(f"{20 + i},{40000 + i * 1000},{city},{churn}")
    res = client.post(
        "/api/datasets/upload",
        files={"file": ("churn_40.csv", ("\n".join(rows) + "\n").encode(), "text/csv")},
    )
    assert res.status_code == 201
    return res.json()["id"]


def test_ml_reference_catalogs_and_full_experiment_api_lifecycle(exp_client: TestClient) -> None:
    # 1. Reference metadata catalogs
    assert len(exp_client.get("/api/ml/problem-types").json()["supported"]) == 3
    assert len(exp_client.get("/api/ml/metrics?problem_type=regression").json()["metrics"]) == 10
    assert len(exp_client.get("/api/ml/splitting-strategies").json()["strategies"]) == 4
    assert len(exp_client.get("/api/ml/cross-validation-strategies").json()["strategies"]) == 7
    assert len(exp_client.get("/api/ml/imbalance-strategies").json()["strategies"]) == 5
    assert len(exp_client.get("/api/ml/resource-profiles").json()["profiles"]) == 3

    ds_id = _upload_classification_csv(exp_client)

    # 2. Problem recommendation
    rec = exp_client.post(
        f"/api/datasets/{ds_id}/ml/problem-recommendation",
        json={"target_column": "churn"},
    )
    assert rec.status_code == 200
    assert rec.json()["recommended_problem_type"] == "binary_classification"
    assert rec.json()["requires_user_confirmation"] is True

    # 3. Create experiment (honest 'draft' initial status)
    cfg = {
        "name": "Churn Experiment 1",
        "target_column": "churn",
        "problem_type": "binary_classification",
        "split": {
            "mode": "train_validation_test",
            "strategy": "stratified",
            "train_size": 0.7,
            "validation_size": 0.15,
            "test_size": 0.15,
            "random_state": 42,
        },
        "cross_validation": {"enabled": True, "strategy": "stratified_kfold", "n_splits": 5},
        "metrics": {
            "primary_metric": "f1",
            "additional_metrics": ["roc_auc"],
            "averaging": "binary",
        },
    }
    created = exp_client.post("/api/experiments", json={"dataset_id": ds_id, "config": cfg})
    assert created.status_code == 201
    exp_id = created.json()["id"]
    assert created.json()["status"] == "draft"

    # 4. Validate -> transitions honestly to 'ready_for_training'
    val = exp_client.post(f"/api/experiments/{exp_id}/validate")
    assert val.status_code == 200
    assert val.json()["ready_for_training"] is True
    assert val.json()["status"] == "ready_for_training"

    # 5. Generate & retrieve split manifest
    split_res = exp_client.post(f"/api/experiments/{exp_id}/split")
    assert split_res.status_code == 201
    assert split_res.json()["train_count"] == 28
    assert split_res.json()["validation_count"] == 6
    assert split_res.json()["test_count"] == 6

    got_split = exp_client.get(f"/api/experiments/{exp_id}/split")
    assert got_split.status_code == 200
    assert got_split.json()["split_id"] == split_res.json()["split_id"]

    # 6. Create immutable snapshot
    snap = exp_client.post(f"/api/experiments/{exp_id}/snapshot")
    assert snap.status_code == 201
    assert snap.json()["split_id"] == split_res.json()["split_id"]
    assert len(exp_client.get(f"/api/experiments/{exp_id}/snapshots").json()) == 1

    # 7. Rename / update / duplicate / list / delete
    upd = exp_client.patch(f"/api/experiments/{exp_id}", json={"name": "Churn Exp Renamed"})
    assert upd.status_code == 200 and upd.json()["version"] == 2

    dup = exp_client.post(f"/api/experiments/{exp_id}/duplicate", json={"name": "Churn Copy"})
    assert dup.status_code == 201 and dup.json()["status"] == "draft"

    listed = exp_client.get(f"/api/experiments?dataset_id={ds_id}")
    assert listed.status_code == 200 and listed.json()["pagination"]["total"] == 2

    # Ensure NO fake training endpoint exists.
    assert exp_client.post(f"/api/experiments/{exp_id}/train").status_code == 404

    # Delete original experiment -> preserves dataset & returns 404 on subsequent lookup.
    assert exp_client.delete(f"/api/experiments/{exp_id}").status_code == 200
    assert exp_client.get(f"/api/experiments/{exp_id}").status_code == 404
    assert exp_client.get(f"/api/datasets/{ds_id}").status_code == 200
    assert exp_client.get(f"/api/experiments/{uuid4()}").status_code == 404
