"""API integration tests for dataset upload and lifecycle management endpoints (AML-021)."""

import io

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.core.config import Settings
from app.core.database import DatabaseError
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService, StorageError
from app.main import create_app


@pytest.fixture()
def api_env(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'api_management.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(
        storage_dir=storage_dir,
        database_url=db_url,
        max_upload_size_mb=1,
        max_total_storage_mb=10,
        max_dataset_rows=500,
        max_dataset_columns=50,
    )
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client, settings


def test_upload_csv_and_xlsx_succeeds_with_201_and_safe_response(api_env):
    _app, client, settings = api_env

    csv_resp = client.post(
        "/api/datasets/upload",
        files={"file": ("../raw/housing.csv", b"rooms,price\n3,250000\n4,320000\n", "text/plain")},
        data={"display_name": "Housing Sample"},
    )
    assert csv_resp.status_code == 201
    body = csv_resp.json()
    assert body["display_name"] == "Housing Sample"
    assert body["original_filename"] == "housing.csv"
    assert body["file_format"] == "csv"
    assert body["row_count"] == 2
    assert body["column_count"] == 2
    assert body["status"] == "ready"
    assert len(body["sha256_checksum"]) == 64
    assert "storage_key" not in body
    assert str(settings.storage_dir) not in csv_resp.text

    xlsx_buf = io.BytesIO()
    pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}).to_excel(
        xlsx_buf, index=False, engine="openpyxl"
    )
    xlsx_buf.seek(0)
    xlsx_resp = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "metrics.xlsx",
                xlsx_buf.getvalue(),
                "application/octet-stream",
            )
        },
    )
    assert xlsx_resp.status_code == 201
    assert xlsx_resp.json()["file_format"] == "xlsx"
    assert xlsx_resp.json()["display_name"] == "metrics"


def test_upload_handles_missing_unsupported_empty_invalid_and_oversized_files(api_env):
    app, client, settings = api_env

    # Missing file
    missing = client.post("/api/datasets/upload")
    assert missing.status_code == 422
    assert missing.json()["code"] == "DATASET_VALIDATION_ERROR"

    # Unsupported extension (even with spoofed text/csv MIME type)
    unsupported = client.post(
        "/api/datasets/upload",
        files={"file": ("script.py", b"print('hi')\n", "text/csv")},
    )
    assert unsupported.status_code == 415
    assert unsupported.json()["code"] == "UNSUPPORTED_DATASET_FORMAT"

    # Empty 0-byte file
    empty = client.post(
        "/api/datasets/upload",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty.status_code == 422
    assert empty.json()["code"] == "DATASET_VALIDATION_ERROR"

    # Header-only CSV (0 data rows)
    header_only = client.post(
        "/api/datasets/upload",
        files={"file": ("headers.csv", b"a,b,c\n", "text/csv")},
    )
    assert header_only.status_code == 422
    assert header_only.json()["code"] == "DATASET_VALIDATION_ERROR"

    # Corrupted XLSX
    bad_xlsx = client.post(
        "/api/datasets/upload",
        files={"file": ("broken.xlsx", b"not-a-zip", "application/octet-stream")},
    )
    assert bad_xlsx.status_code == 422
    assert bad_xlsx.json()["code"] == "DATASET_VALIDATION_ERROR"

    # Oversized file (tighten storage service cap cleanly for test)
    app.state.storage_service = LocalStorageService(
        base_dir=settings.storage_dir,
        max_file_size_bytes=32,
        max_total_storage_bytes=32,
    )
    oversized = client.post(
        "/api/datasets/upload",
        files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 20, "text/csv")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["code"] == "DATASET_TOO_LARGE"


def test_upload_handles_storage_database_and_unexpected_failures_safely(api_env, monkeypatch):
    app, client, settings = api_env

    # Storage failure
    def fail_storage(*_args, **_kwargs):
        raise StorageError("disk failure /internal/secret/path")

    monkeypatch.setattr(app.state.storage_service, "save_stream", fail_storage)
    storage_err = client.post(
        "/api/datasets/upload",
        files={"file": ("ok.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert storage_err.status_code == 500
    assert storage_err.json()["code"] == "STORAGE_ERROR"
    assert "/internal/secret/path" not in storage_err.text
    monkeypatch.undo()

    # Database failure -> rolls back and removes stored file
    from app.repositories.dataset_repository import SQLAlchemyDatasetRepository

    def fail_db_create(_self, _params):
        raise DatabaseError("sqlite locked /secret/db")

    monkeypatch.setattr(SQLAlchemyDatasetRepository, "create", fail_db_create)
    db_err = client.post(
        "/api/datasets/upload",
        files={"file": ("ok.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert db_err.status_code == 500
    assert db_err.json()["code"] == "DATABASE_ERROR"
    assert "/secret/db" not in db_err.text
    stored_files = [
        p.name for p in (settings.storage_dir / "datasets").iterdir() if p.name != ".gitkeep"
    ]
    assert stored_files == []
    monkeypatch.undo()

    # Unexpected internal error -> generic 500 without traceback
    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected private detail")

    monkeypatch.setattr(app.state.storage_service, "save_stream", boom)
    unexpected = client.post(
        "/api/datasets/upload",
        files={"file": ("ok.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert unexpected.status_code == 500
    assert unexpected.json() == {"detail": "Internal server error."}
    assert "unexpected private detail" not in unexpected.text


def test_list_datasets_pagination_ordering_and_get_metadata(api_env):
    _app, client, _settings = api_env

    # Empty state
    empty_list = client.get("/api/datasets")
    assert empty_list.status_code == 200
    assert empty_list.json() == {
        "items": [],
        "pagination": {"total": 0, "limit": 20, "offset": 0, "has_more": False},
    }

    uploaded_ids = []
    for idx in range(3):
        resp = client.post(
            "/api/datasets/upload",
            files={"file": (f"sample_{idx}.csv", f"a,b\n{idx},{idx + 1}\n".encode(), "text/csv")},
            data={"display_name": f"Dataset {idx}"},
        )
        assert resp.status_code == 201
        uploaded_ids.append(resp.json()["id"])

    # Bounded pagination
    page_1 = client.get("/api/datasets", params={"limit": 2, "offset": 0})
    assert page_1.status_code == 200
    body_1 = page_1.json()
    assert body_1["pagination"] == {"total": 3, "limit": 2, "offset": 0, "has_more": True}
    assert len(body_1["items"]) == 2
    assert body_1["items"][0]["display_name"] == "Dataset 2"

    page_2 = client.get("/api/datasets", params={"limit": 2, "offset": 2, "status": "ready"})
    assert page_2.status_code == 200
    body_2 = page_2.json()
    assert body_2["pagination"] == {"total": 3, "limit": 2, "offset": 2, "has_more": False}
    assert len(body_2["items"]) == 1
    assert body_2["items"][0]["display_name"] == "Dataset 0"

    # Invalid pagination bounds
    assert client.get("/api/datasets", params={"limit": 0}).status_code == 422
    assert client.get("/api/datasets", params={"limit": 101}).status_code == 422
    assert client.get("/api/datasets", params={"offset": -1}).status_code == 422

    # Get single metadata
    single = client.get(f"/api/datasets/{uploaded_ids[1]}")
    assert single.status_code == 200
    meta = single.json()
    assert meta["id"] == uploaded_ids[1]
    assert meta["display_name"] == "Dataset 1"
    assert meta["file_format"] == "csv"
    assert meta["row_count"] == 1
    assert meta["column_count"] == 2
    assert meta["status"] == "ready"
    assert "created_at" in meta and "updated_at" in meta
    assert "storage_key" not in meta

    # Missing UUID & invalid UUID
    missing_resp = client.get("/api/datasets/00000000-0000-4000-8000-000000000000")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["code"] == "DATASET_NOT_FOUND"

    invalid_resp = client.get("/api/datasets/not-a-uuid")
    assert invalid_resp.status_code == 422
    assert invalid_resp.json()["code"] == "INVALID_DATASET_ID"


def test_rename_dataset_preserves_storage_key_and_rejects_unsafe_names(api_env):
    app, client, _settings = api_env

    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("raw_sales.csv", b"a,b\n1,2\n", "text/csv")},
        data={"display_name": "Initial Name"},
    )
    assert upload.status_code == 201
    dataset_id = upload.json()["id"]

    with app.state.db_manager.session_scope() as session:
        from app.models.dataset import Dataset

        original_storage_key = session.get(Dataset, dataset_id).storage_key

    renamed = client.patch(
        f"/api/datasets/{dataset_id}",
        json={"display_name": "  Q4 Sales Clean  "},
    )
    assert renamed.status_code == 200
    body = renamed.json()
    assert body["display_name"] == "Q4 Sales Clean"
    assert body["original_filename"] == "raw_sales.csv"
    assert body["updated_at"] >= upload.json()["updated_at"]
    assert "storage_key" not in body

    with app.state.db_manager.session_scope() as session:
        from app.models.dataset import Dataset

        assert session.get(Dataset, dataset_id).storage_key == original_storage_key

    # Reject path traversal / separators / blank / too long
    for bad_name in ("   ", "a" * 121, "../escape", "dir/name", "win\\path"):
        bad_resp = client.patch(
            f"/api/datasets/{dataset_id}",
            json={"display_name": bad_name},
        )
        assert bad_resp.status_code == 422

    # Missing & invalid ID
    assert (
        client.patch(
            "/api/datasets/00000000-0000-4000-8000-000000000000",
            json={"display_name": "Valid"},
        ).status_code
        == 404
    )
    assert (
        client.patch(
            "/api/datasets/bad-id",
            json={"display_name": "Valid"},
        ).status_code
        == 422
    )


def test_download_dataset_streams_original_bytes_and_handles_errors(api_env):
    app, client, settings = api_env
    original_csv = b"item,formula_col\nwidget,=1+1\n"

    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("../dir/original_data.csv", original_csv, "text/csv")},
    )
    assert upload.status_code == 201
    dataset_id = upload.json()["id"]

    download = client.get(f"/api/datasets/{dataset_id}/download")
    assert download.status_code == 200
    assert download.content == original_csv
    assert download.headers["content-disposition"] == 'attachment; filename="original_data.csv"'
    assert download.headers["x-content-type-options"] == "nosniff"
    assert download.headers["cache-control"] == "no-store"
    assert download.headers["content-type"].startswith("text/csv")
    assert str(settings.storage_dir) not in str(download.headers)

    # Missing UUID & invalid UUID
    assert (
        client.get("/api/datasets/00000000-0000-4000-8000-000000000000/download").status_code == 404
    )
    assert client.get("/api/datasets/not-a-uuid/download").status_code == 422

    # Missing backing file -> 500 DATASET_STORAGE_MISSING with no OS path leaked
    with app.state.db_manager.session_scope() as session:
        from app.models.dataset import Dataset

        storage_key = session.get(Dataset, dataset_id).storage_key
    app.state.storage_service.delete_file("datasets", storage_key)

    missing_file_resp = client.get(f"/api/datasets/{dataset_id}/download")
    assert missing_file_resp.status_code == 500
    assert missing_file_resp.json()["code"] == "DATASET_STORAGE_MISSING"
    assert str(settings.storage_dir) not in missing_file_resp.text


def test_delete_dataset_removes_file_and_record_and_handles_repeat_and_missing_file(api_env):
    app, client, settings = api_env

    # Normal upload + delete + repeat delete
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("to_delete.csv", b"a,b\n1,2\n", "text/csv")},
    )
    dataset_id = upload.json()["id"]

    deleted = client.delete(f"/api/datasets/{dataset_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {
        "id": dataset_id,
        "deleted": True,
        "message": "Dataset deleted successfully.",
    }
    assert client.get(f"/api/datasets/{dataset_id}").status_code == 404
    assert client.delete(f"/api/datasets/{dataset_id}").status_code == 404
    stored_files = [
        p.name for p in (settings.storage_dir / "datasets").iterdir() if p.name != ".gitkeep"
    ]
    assert stored_files == []

    # Missing backing file (inconsistent storage state) -> still cleans up DB record cleanly
    upload_orphan = client.post(
        "/api/datasets/upload",
        files={"file": ("orphan.csv", b"a,b\n1,2\n", "text/csv")},
    )
    orphan_id = upload_orphan.json()["id"]
    with app.state.db_manager.session_scope() as session:
        from app.models.dataset import Dataset

        orphan_key = session.get(Dataset, orphan_id).storage_key
    app.state.storage_service.delete_file("datasets", orphan_key)

    orphan_del = client.delete(f"/api/datasets/{orphan_id}")
    assert orphan_del.status_code == 200
    assert client.get(f"/api/datasets/{orphan_id}").status_code == 404


def test_delete_dataset_handles_storage_and_database_failures_safely(api_env, monkeypatch):
    app, client, settings = api_env

    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("locked.csv", b"a,b\n1,2\n", "text/csv")},
    )
    dataset_id = upload.json()["id"]

    # Storage failure leaves record in `deleting` (409 on download) and does not leak path
    def fail_delete_file(*_args, **_kwargs):
        raise StorageError("permission denied /secret/storage/path")

    monkeypatch.setattr(app.state.storage_service, "delete_file", fail_delete_file)
    storage_fail = client.delete(f"/api/datasets/{dataset_id}")
    assert storage_fail.status_code == 500
    assert storage_fail.json()["code"] == "STORAGE_DELETE_ERROR"
    assert "/secret/storage/path" not in storage_fail.text

    meta = client.get(f"/api/datasets/{dataset_id}")
    assert meta.status_code == 200
    assert meta.json()["status"] == "deleting"
    assert client.get(f"/api/datasets/{dataset_id}/download").status_code == 409
    monkeypatch.undo()

    # Retrying delete now succeeds cleanly once storage is healthy again
    retry_delete = client.delete(f"/api/datasets/{dataset_id}")
    assert retry_delete.status_code == 200
    assert client.get(f"/api/datasets/{dataset_id}").status_code == 404

    # Database failure during final record delete
    from app.repositories.dataset_repository import SQLAlchemyDatasetRepository

    upload2 = client.post(
        "/api/datasets/upload",
        files={"file": ("db_fail.csv", b"a,b\n1,2\n", "text/csv")},
    )
    dataset_id2 = upload2.json()["id"]

    def fail_repo_delete(_self, _dataset_id):
        raise DatabaseError("db write failed")

    monkeypatch.setattr(SQLAlchemyDatasetRepository, "delete", fail_repo_delete)
    db_fail = client.delete(f"/api/datasets/{dataset_id2}")
    assert db_fail.status_code == 500
    assert db_fail.json()["code"] == "DATABASE_ERROR"
    assert str(settings.storage_dir) not in db_fail.text
    monkeypatch.undo()

    # Invalid UUID
    assert client.delete("/api/datasets/invalid-id").status_code == 422
