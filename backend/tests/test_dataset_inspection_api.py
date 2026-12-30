"""API integration tests for dataset preview and analysis endpoints (AML-022)."""

import io
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.models.dataset import DatasetFormat, DatasetStatus
from app.repositories.dataset_repository import DatasetCreateParams, SQLAlchemyDatasetRepository


@pytest.fixture()
def inspect_api_env(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'inspect_api.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(
        storage_dir=storage_dir,
        database_url=db_url,
        max_dataset_rows=500,
        max_dataset_columns=50,
    )
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client, settings


def _seed(
    app,
    *,
    payload: bytes,
    extension: str = ".csv",
    display_name: str = "Sample Data",
    status: DatasetStatus = DatasetStatus.READY,
    write_file: bool = True,
) -> str:
    if write_file:
        stored = app.state.storage_service.save_stream(
            "datasets", io.BytesIO(payload), extension=extension
        )
        storage_key = stored.storage_key
        size_bytes = stored.size_bytes
        checksum = stored.sha256_checksum
    else:
        storage_key = uuid4().hex + extension
        size_bytes = max(len(payload), 1)
        checksum = "0" * 64

    fmt = DatasetFormat.CSV if extension == ".csv" else DatasetFormat.XLSX
    with app.state.db_manager.session_scope() as session:
        repo = SQLAlchemyDatasetRepository(session)
        rec = repo.create(
            DatasetCreateParams(
                display_name=display_name,
                original_filename=f"{display_name.lower().replace(' ', '_')}{extension}",
                storage_key=storage_key,
                file_format=fmt,
                file_size_bytes=size_bytes,
                sha256_checksum=checksum,
                status=status,
            )
        )
        return rec.id


def test_preview_endpoint_returns_paginated_json_and_handles_all_errors(
    inspect_api_env, monkeypatch
):
    app, client, settings = inspect_api_env
    dataset_id = _seed(
        app,
        payload=b"id,city,value\n1,Paris,10.5\n2,Berlin,\n3,Rome,inf\n4,Madrid,22.0\n",
        display_name="Europe Cities",
    )

    resp = client.get(
        f"/api/datasets/{dataset_id}/preview",
        params={"page": 1, "page_size": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["dataset_id"] == dataset_id
    assert body["columns"] == ["id", "city", "value"]
    assert body["page"] == 1
    assert body["page_size"] == 2
    assert body["total_rows"] == 4
    assert body["total_pages"] == 2
    assert body["preview_rows"] == 2
    assert body["has_previous"] is False
    assert body["has_next"] is True
    assert body["rows"][1]["value"] is None

    page_2 = client.get(
        f"/api/datasets/{dataset_id}/preview",
        params={"page": 2, "page_size": 2},
    )
    assert page_2.status_code == 200
    assert page_2.json()["rows"][0]["value"] is None  # inf -> null
    assert page_2.json()["has_previous"] is True
    assert page_2.json()["has_next"] is False

    # Invalid pagination parameters -> 422
    assert client.get(f"/api/datasets/{dataset_id}/preview", params={"page": 0}).status_code == 422
    assert (
        client.get(f"/api/datasets/{dataset_id}/preview", params={"page_size": 101}).status_code
        == 422
    )
    assert (
        client.get(f"/api/datasets/{dataset_id}/preview", params={"offset": -1}).status_code == 422
    )

    # Invalid UUID & missing dataset
    assert client.get("/api/datasets/not-a-uuid/preview").status_code == 422
    assert (
        client.get("/api/datasets/00000000-0000-4000-8000-000000000000/preview").status_code == 404
    )

    # Non-ready dataset -> 409
    uploading_id = _seed(app, payload=b"a,b\n1,2\n", status=DatasetStatus.UPLOADING)
    assert client.get(f"/api/datasets/{uploading_id}/preview").status_code == 409

    # Missing stored file -> 500 DATASET_STORAGE_MISSING (no OS path leaked)
    missing_file_id = _seed(app, payload=b"a,b\n1,2\n", write_file=False)
    missing_resp = client.get(f"/api/datasets/{missing_file_id}/preview")
    assert missing_resp.status_code == 500
    assert missing_resp.json()["code"] == "DATASET_STORAGE_MISSING"
    assert str(settings.storage_dir) not in missing_resp.text

    # Malformed dataset -> 422
    bad_xlsx_id = _seed(app, payload=b"not-an-excel-zip", extension=".xlsx")
    bad_resp = client.get(f"/api/datasets/{bad_xlsx_id}/preview")
    assert bad_resp.status_code == 422
    assert bad_resp.json()["code"] == "DATASET_VALIDATION_ERROR"

    # Unexpected internal failure -> generic 500
    from app.services.dataset_inspection_service import DatasetInspectionService

    def boom(*_args, **_kwargs):
        raise RuntimeError("private traceback detail")

    monkeypatch.setattr(DatasetInspectionService, "get_preview", boom)
    err_resp = client.get(f"/api/datasets/{dataset_id}/preview")
    assert err_resp.status_code == 500
    assert err_resp.json() == {"detail": "Internal server error."}
    assert "private traceback" not in err_resp.text
