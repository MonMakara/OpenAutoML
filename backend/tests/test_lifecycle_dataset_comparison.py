"""Tests for dataset version schema, summary & compatibility comparison (AML-120)."""

import io
from pathlib import Path

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.dataset_comparison import DatasetVersionComparisonService
from app.lifecycle.dataset_versions import DatasetVersionService
from app.models.dataset import Dataset


def test_dataset_version_comparison_compatible_and_incompatible_changes(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'ds_cmp.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    v1_bytes = b"age,income,label\n25,50000,0\n35,60000,1\n45,,0\n"
    stored_v1 = storage.save_stream("datasets", io.BytesIO(v1_bytes), extension=".csv")
    with db.session_scope() as session:
        session.add(
            Dataset(
                id="ds-cmp-1",
                display_name="Customers",
                original_filename="cust.csv",
                storage_key=stored_v1.storage_key,
                file_format="csv",
                file_size_bytes=stored_v1.size_bytes,
                sha256_checksum=stored_v1.sha256_checksum,
                row_count=3,
                column_count=3,
                status="ready",
            )
        )

    ver_svc = DatasetVersionService(db_manager=db, storage_service=storage, settings=settings)
    v1_id = ver_svc.ensure_initial_version("ds-cmp-1")

    # v2: additive column + more rows + fewer missing values (compatible schema)
    v2_bytes = (
        b"age,income,score,label\n25,50000,0.8,0\n35,60000,0.9,1\n45,70000,0.7,0\n55,80000,0.6,1\n"
    )
    v2 = ver_svc.upload_new_version(
        "ds-cmp-1", stream=io.BytesIO(v2_bytes), original_filename="cust_v2.csv"
    )

    # v3: removed `income` and changed `age` to categorical text (potentially incompatible!)
    v3_bytes = b"age,label\nyoung,0\nmiddle,1\nsenior,0\n"
    v3 = ver_svc.upload_new_version(
        "ds-cmp-1", stream=io.BytesIO(v3_bytes), original_filename="cust_v3.csv"
    )

    cmp_svc = DatasetVersionComparisonService(db)
    c12 = cmp_svc.compare_versions("ds-cmp-1", v1_id, v2["id"])
    assert c12["compatibility"] == "compatible_schema"
    assert c12["deltas"]["row_count_delta"] == 1
    assert c12["schema_changes"]["added_columns"] == ["score"]
    assert c12["schema_changes"]["removed_columns"] == []
    assert any(m["column"] == "income" and m["delta"] == -1 for m in c12["missing_value_changes"])
    assert any(n["column"] == "age" for n in c12["numerical_summary_changes"])
    assert "row-level diffs are not claimed" in c12["methodology_disclosure"]

    c13 = cmp_svc.compare_versions("ds-cmp-1", v1_id, v3["id"])
    assert c13["compatibility"] == "potentially_incompatible"
    assert "income" in c13["schema_changes"]["removed_columns"]
    assert any(tc["column"] == "age" for tc in c13["schema_changes"]["type_changes"])
