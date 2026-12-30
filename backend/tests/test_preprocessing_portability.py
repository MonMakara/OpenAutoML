"""Tests for safe JSON configuration export and validated import."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.preprocessing.common import MAX_CONFIG_IMPORT_BYTES


@pytest.fixture()
def port_client(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'portability.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_config_export_and_import_roundtrip_and_security_rejections(
    port_client: TestClient,
) -> None:
    up = port_client.post(
        "/api/datasets/upload",
        files={"file": ("data.csv", b"age,city,churn\n25,Austin,no\n35,Denver,yes\n", "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    cfg_payload = {
        "name": "Reusable Pipeline",
        "target_column": "churn",
        "steps": [
            {
                "id": "s1",
                "category": "encoding",
                "operation": "one_hot_encode",
                "columns": ["city"],
                "params": {"max_categories": 10},
            },
            {
                "id": "s2",
                "category": "scaling",
                "operation": "standard_scale",
                "columns": ["age"],
                "params": {},
            },
        ],
    }
    created = port_client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations",
        json={"config": cfg_payload},
    )
    assert created.status_code == 201
    cfg_id = created.json()["id"]

    # Export JSON with safe headers
    exported = port_client.get(f"/api/preprocessing/configurations/{cfg_id}/export")
    assert exported.status_code == 200
    assert exported.headers["x-content-type-options"] == "nosniff"
    assert "attachment; filename=" in exported.headers["content-disposition"]

    # Import back onto dataset -> valid and ready to save
    imported = port_client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations/import",
        files={"file": ("exported.json", exported.content, "application/json")},
    )
    assert imported.status_code == 200
    assert imported.json()["ready_to_save"] is True
    assert imported.json()["config"]["name"] == "Reusable Pipeline"

    # Reject pickle / joblib files immediately
    pkl = port_client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations/import",
        files={"file": ("evil.pkl", b"\x80\x04\x95", "application/octet-stream")},
    )
    assert pkl.status_code == 422

    joblib_req = port_client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations/import",
        files={"file": ("model.joblib", b"binary\x00data", "application/octet-stream")},
    )
    assert joblib_req.status_code == 422

    # Reject oversized JSON
    huge = b"{" + b" " * (MAX_CONFIG_IMPORT_BYTES + 10) + b"}"
    oversized = port_client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations/import",
        files={"file": ("huge.json", huge, "application/json")},
    )
    assert oversized.status_code == 422
