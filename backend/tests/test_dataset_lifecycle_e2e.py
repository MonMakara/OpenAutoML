"""End-to-end dataset lifecycle & restart persistence tests (AML-021)."""

import hashlib

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


def _non_gitkeep_files(directory):
    return [entry.name for entry in directory.iterdir() if entry.name != ".gitkeep"]


def test_full_dataset_lifecycle_survives_app_restart_and_cleans_up(tmp_path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'lifecycle.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    original_csv = b"city,revenue,target\nBoston,1200.5,1\nSeattle,980.0,0\n"
    expected_sha256 = hashlib.sha256(original_csv).hexdigest()

    # --- App Session 1: Upload -> Get -> List -> Rename -> Download ---
    app_v1 = create_app(settings)
    with TestClient(app_v1) as client:
        # 1. Upload dataset
        upload_resp = client.post(
            "/api/datasets/upload",
            files={"file": ("quarterly_revenue.csv", original_csv, "text/csv")},
            data={"display_name": "Q1 Revenue"},
        )
        assert upload_resp.status_code == 201
        uploaded = upload_resp.json()
        dataset_id = uploaded["id"]
        assert uploaded["sha256_checksum"] == expected_sha256
        assert uploaded["row_count"] == 2
        assert uploaded["column_count"] == 3
        assert len(_non_gitkeep_files(storage_dir / "datasets")) == 1

        # 2. Retrieve dataset metadata
        meta_resp = client.get(f"/api/datasets/{dataset_id}")
        assert meta_resp.status_code == 200
        assert meta_resp.json()["display_name"] == "Q1 Revenue"

        # 3. List dataset
        list_resp = client.get("/api/datasets", params={"limit": 10, "offset": 0})
        assert list_resp.status_code == 200
        assert list_resp.json()["pagination"]["total"] == 1
        assert list_resp.json()["items"][0]["id"] == dataset_id

        # 4. Rename dataset
        rename_resp = client.patch(
            f"/api/datasets/{dataset_id}",
            json={"display_name": "Q1 Revenue Verified"},
        )
        assert rename_resp.status_code == 200
        assert rename_resp.json()["display_name"] == "Q1 Revenue Verified"
        assert rename_resp.json()["original_filename"] == "quarterly_revenue.csv"

        # 5. Download original file
        download_resp = client.get(f"/api/datasets/{dataset_id}/download")
        assert download_resp.status_code == 200
        assert download_resp.content == original_csv
        assert (
            download_resp.headers["content-disposition"]
            == 'attachment; filename="quarterly_revenue.csv"'
        )

    # --- 6. Restart the application (fresh FastAPI app & DB pool) ---
    app_v2 = create_app(settings)
    with TestClient(app_v2) as client:
        # 7. Verify persistence across restart
        persisted_meta = client.get(f"/api/datasets/{dataset_id}")
        assert persisted_meta.status_code == 200
        assert persisted_meta.json()["display_name"] == "Q1 Revenue Verified"
        assert persisted_meta.json()["sha256_checksum"] == expected_sha256

        persisted_download = client.get(f"/api/datasets/{dataset_id}/download")
        assert persisted_download.status_code == 200
        assert persisted_download.content == original_csv

        # Failure case: rejecting bad upload leaves persisted dataset intact and no orphans
        bad_upload = client.post(
            "/api/datasets/upload",
            files={"file": ("bad.csv", b"col_only\n", "text/csv")},
        )
        assert bad_upload.status_code == 422
        assert len(_non_gitkeep_files(storage_dir / "datasets")) == 1

        # 8. Delete the dataset
        delete_resp = client.delete(f"/api/datasets/{dataset_id}")
        assert delete_resp.status_code == 200
        assert delete_resp.json()["deleted"] is True

    # --- 9. Verify cleanup persists after another restart ---
    app_v3 = create_app(settings)
    with TestClient(app_v3) as client:
        assert client.get(f"/api/datasets/{dataset_id}").status_code == 404
        assert client.get(f"/api/datasets/{dataset_id}/download").status_code == 404
        assert client.delete(f"/api/datasets/{dataset_id}").status_code == 404
        assert client.get("/api/datasets").json()["pagination"]["total"] == 0
        assert _non_gitkeep_files(storage_dir / "datasets") == []
        assert _non_gitkeep_files(storage_dir / "temporary") == []
