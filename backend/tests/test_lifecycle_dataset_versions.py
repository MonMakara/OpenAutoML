"""Tests for immutable dataset version tracking & atomic upload cleanup (AML-120)."""

import io
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.dataset_versions import DatasetVersionService
from app.lifecycle.exceptions import DatasetVersionError
from app.models.dataset import Dataset
from app.models.experiment import Experiment


def test_immutable_dataset_version_upload_restore_and_cleanup(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'ds_ver.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    # Seed v1 dataset directly (simulating pre-M12 dataset)
    v1_bytes = b"x1,x2,y\n1.0,2.0,0\n3.0,4.0,1\n"
    stored_v1 = storage.save_stream("datasets", io.BytesIO(v1_bytes), extension=".csv")
    with db.session_scope() as session:
        ds = Dataset(
            id="ds-ver-1",
            display_name="Sales",
            original_filename="sales.csv",
            storage_key=stored_v1.storage_key,
            file_format="csv",
            file_size_bytes=stored_v1.size_bytes,
            sha256_checksum=stored_v1.sha256_checksum,
            row_count=2,
            column_count=3,
            status="ready",
        )
        session.add(ds)
        session.flush()
        session.add(
            Experiment(
                id="exp-ver-1",
                dataset_id="ds-ver-1",
                dataset_checksum=stored_v1.sha256_checksum,
                name="Sales Exp",
                target_column="y",
                problem_type="binary_classification",
                status="draft",
                config_json="{}",
            )
        )

    svc = DatasetVersionService(db_manager=db, storage_service=storage, settings=settings)

    # Lazy backfill creates v1 automatically with schema fingerprint and never exposes storage_key
    versions = svc.list_versions("ds-ver-1")
    assert len(versions) == 1
    assert versions[0]["version_number"] == 1
    assert "storage_key" not in versions[0]
    assert len(versions[0]["schema_fingerprint"]) == 64
    v1_id = versions[0]["id"]

    # Upload immutable v2 -> v1 remains untouched on disk!
    v2_bytes = b"x1,x2,x3,y\n1.0,2.0,9.0,0\n3.0,4.0,8.0,1\n5.0,6.0,7.0,0\n"
    v2 = svc.upload_new_version(
        "ds-ver-1",
        stream=io.BytesIO(v2_bytes),
        original_filename="sales_v2.csv",
        description="Added x3 feature",
        activate=True,
    )
    assert v2["version_number"] == 2
    assert v2["row_count"] == 3
    assert v2["column_count"] == 4
    assert v2["schema_fingerprint"] != versions[0]["schema_fingerprint"]
    assert storage.exists("datasets", stored_v1.storage_key)

    # Select v2 for experiment
    selected = svc.select_version_for_experiment("exp-ver-1", v2["id"])
    assert selected["id"] == v2["id"]

    # Restore access to v1 without deleting v2
    restored = svc.restore_version_access("ds-ver-1", v1_id)
    assert restored["version_number"] == 1
    assert len(svc.list_versions("ds-ver-1")) == 2

    # Invalid file extension rejected cleanly without leaving orphaned files
    before_files = set((settings.storage_dir / "datasets").iterdir())
    with pytest.raises(DatasetVersionError):
        svc.upload_new_version(
            "ds-ver-1",
            stream=io.BytesIO(b"bad"),
            original_filename="evil.exe",
        )
    assert set((settings.storage_dir / "datasets").iterdir()) == before_files
