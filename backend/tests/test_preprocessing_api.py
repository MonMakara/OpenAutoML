"""Integration tests for all Milestone 4 Preprocessing REST API endpoints."""

from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


@pytest.fixture()
def prep_client(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'prep_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _upload_csv(client: TestClient) -> str:
    csv_bytes = (
        b"age,income,city,churn\n"
        b"25,50000,Austin,no\n"
        b"30,60000,Denver,yes\n"
        b",70000,Austin,no\n"
        b"45,90000,,no\n"
        b"25,50000,Austin,no\n"
    )
    res = client.post(
        "/api/datasets/upload",
        files={"file": ("prep_sample.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 201
    return res.json()["id"]


def test_preprocessing_options_recommendations_validate_preview_and_crud(
    prep_client: TestClient,
) -> None:
    ds_id = _upload_csv(prep_client)

    # 1. Options
    opts = prep_client.get(f"/api/datasets/{ds_id}/preprocessing/options")
    assert opts.status_code == 200
    assert len(opts.json()["operations"]) >= 25

    # 2. Recommendations
    recs = prep_client.post(
        f"/api/datasets/{ds_id}/preprocessing/recommendations",
        json={"target_column": "churn"},
    )
    assert recs.status_code == 200
    suggested_cfg = recs.json()["suggested_config"]

    # 3. Validate
    val = prep_client.post(
        f"/api/datasets/{ds_id}/preprocessing/validate",
        json={"config": suggested_cfg},
    )
    assert val.status_code == 200
    assert val.json()["valid"] is True

    # 4. Preview
    prev = prep_client.post(
        f"/api/datasets/{ds_id}/preprocessing/preview",
        json={"config": suggested_cfg, "display_rows": 5},
    )
    assert prev.status_code == 200
    prev_data = prev.json()
    assert prev_data["exploratory_preview_only"] is True
    assert prev_data["processed_summary"]["missing_cells"] == 0

    # 5. Create, list, get, update, duplicate, delete persisted configuration
    created = prep_client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations",
        json={"config": suggested_cfg},
    )
    assert created.status_code == 201
    cfg_id = created.json()["id"]
    assert created.json()["version"] == 1
    assert created.json()["checksum_matches_dataset"] is True

    listed = prep_client.get(f"/api/datasets/{ds_id}/preprocessing/configurations")
    assert listed.status_code == 200
    assert listed.json()["pagination"]["total"] == 1

    fetched = prep_client.get(f"/api/preprocessing/configurations/{cfg_id}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == cfg_id

    updated = prep_client.patch(
        f"/api/preprocessing/configurations/{cfg_id}",
        json={"name": "Customized Starter", "config": suggested_cfg},
    )
    assert updated.status_code == 200
    assert updated.json()["version"] == 2
    assert updated.json()["name"] == "Customized Starter"

    cloned = prep_client.post(
        f"/api/preprocessing/configurations/{cfg_id}/duplicate",
        json={"name": "Cloned Starter"},
    )
    assert cloned.status_code == 201
    assert cloned.json()["name"] == "Cloned Starter"
    assert cloned.json()["version"] == 1

    deleted = prep_client.delete(f"/api/preprocessing/configurations/{cfg_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert prep_client.get(f"/api/preprocessing/configurations/{cfg_id}").status_code == 404


def test_preprocessing_api_rejects_arbitrary_operations_and_missing_ids(
    prep_client: TestClient,
) -> None:
    ds_id = _upload_csv(prep_client)

    bad_op = prep_client.post(
        f"/api/datasets/{ds_id}/preprocessing/validate",
        json={
            "config": {
                "name": "Malicious",
                "steps": [
                    {
                        "id": "x1",
                        "category": "transformations",
                        "operation": "__import__('os').system('id')",
                        "columns": ["age"],
                    }
                ],
            }
        },
    )
    assert bad_op.status_code == 422

    assert prep_client.get(f"/api/preprocessing/configurations/{uuid4()}").status_code == 404
    assert prep_client.get("/api/preprocessing/configurations/not-a-uuid").status_code == 422
