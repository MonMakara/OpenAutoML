"""Security and edge-case regression tests for storage, dataset parsing, and API errors."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.core.storage import (
    InvalidStoragePathError,
    LocalStorageService,
    StorageError,
    sanitize_filename,
)
from app.main import create_app
from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.dataset_loader import get_dataset_preview, load_dataset
from app.ml_engine.exceptions import (
    DatasetLimitExceededError,
    DatasetParseError,
    UnsafeDatasetError,
)


def test_sanitize_filename_strips_paths_and_unsafe_chars():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("C:\\Users\\alice\\my data (1).csv") == "my_data_1_.csv"
    assert sanitize_filename("...hidden.csv") == "hidden.csv"


def test_sanitize_filename_rejects_empty_input():
    with pytest.raises(StorageError):
        sanitize_filename("   ")


def test_storage_service_save_resolve_and_delete(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)

    key, saved_path = storage.save_bytes("datasets", b"a,b\n1,2\n", extension=".csv")

    assert saved_path.exists()
    assert saved_path.is_relative_to(tmp_path / "datasets")
    assert storage.resolve_safe_path("datasets", key) == saved_path
    assert storage.delete_file("datasets", key) is True
    assert storage.delete_file("datasets", key) is False


@pytest.mark.parametrize(
    "bad_key",
    [
        "../secret.csv",
        "/etc/passwd",
        "subdir/file.csv",
        "user-supplied-name.csv",
    ],
)
def test_storage_service_rejects_traversal_and_non_uuid_keys(tmp_path, bad_key):
    storage = LocalStorageService(base_dir=tmp_path)

    with pytest.raises(InvalidStoragePathError):
        storage.resolve_safe_path("datasets", bad_key)


def test_storage_service_rejects_unknown_category(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)

    with pytest.raises(StorageError):
        storage.save_bytes("unknown", b"data", extension=".csv")


def test_csv_with_nul_bytes_is_rejected(tmp_path):
    binary_csv = tmp_path / "disguised.csv"
    binary_csv.write_bytes(b"col1,col2\n\x00\x01\x02,bad\n")

    with pytest.raises(DatasetParseError, match="binary data"):
        load_dataset(binary_csv)


def test_csv_exceeding_row_limit_is_rejected(tmp_path):
    csv_file = tmp_path / "many_rows.csv"
    csv_file.write_text("a,b\n1,2\n3,4\n5,6\n", encoding="utf-8")

    with pytest.raises(DatasetLimitExceededError, match="row count"):
        load_dataset(csv_file, max_rows=2)


def test_csv_exceeding_column_limit_is_rejected(tmp_path):
    csv_file = tmp_path / "many_cols.csv"
    csv_file.write_text("c1,c2,c3,c4\n1,2,3,4\n", encoding="utf-8")

    with pytest.raises(DatasetLimitExceededError, match="columns"):
        load_dataset(csv_file, max_columns=3)


def test_xlsx_zip_slip_entry_is_rejected(tmp_path):
    evil_xlsx = tmp_path / "zipslip.xlsx"
    with ZipFile(evil_xlsx, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("../escape.xml", "<xml/>")

    with pytest.raises(UnsafeDatasetError, match="unsafe entry path"):
        load_dataset(evil_xlsx)


def test_xlsx_uncompressed_size_limit_blocks_zip_bomb(tmp_path):
    bomb_xlsx = tmp_path / "bomb.xlsx"
    with ZipFile(bomb_xlsx, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", "A" * 50_000)

    with pytest.raises(DatasetLimitExceededError, match="uncompressed size"):
        load_dataset(bomb_xlsx, max_xlsx_uncompressed_bytes=10_000)


def test_xlsx_member_count_limit_is_enforced(tmp_path):
    crowded_xlsx = tmp_path / "many_members.xlsx"
    with ZipFile(crowded_xlsx, "w", compression=ZIP_DEFLATED) as archive:
        for idx in range(5):
            archive.writestr(f"xl/item_{idx}.xml", "<x/>")

    with pytest.raises(DatasetLimitExceededError, match="entries"):
        load_dataset(crowded_xlsx, max_xlsx_members=3)


def test_duplicate_and_blank_headers_normalize_and_analyze_cleanly(tmp_path):
    csv_file = tmp_path / "dup_headers.csv"
    csv_file.write_text("age, age , \n10,20,cat\n30,40,dog\n", encoding="utf-8")

    df = load_dataset(csv_file)
    analysis = analyze_dataset(df)

    assert list(df.columns) == ["age", "age_2", "unnamed_3"]
    assert analysis["column_count"] == 3
    assert len(analysis["columns"]) == 3


def test_non_finite_floats_produce_strict_json_in_preview_and_analysis():
    df = pd.DataFrame(
        {
            "metric": [1.0, float("inf"), float("-inf"), 3.0],
            "label": ["a", "b", "c", "d"],
        }
    )

    preview = get_dataset_preview(df, num_rows=4)
    analysis = analyze_dataset(df)

    # allow_nan=False enforces strict RFC 8259 JSON compliance.
    assert json.dumps(preview, allow_nan=False)
    assert json.dumps(analysis, allow_nan=False)

    assert preview["rows"][1]["metric"] is None
    assert preview["rows"][2]["metric"] is None

    metric_col = next(c for c in analysis["columns"] if c["name"] == "metric")
    assert metric_col["min"] == 1.0
    assert metric_col["max"] == 3.0
    assert metric_col["mean"] == 2.0


def test_unhandled_api_exception_returns_generic_500_without_leaking_details():
    test_app = create_app()

    @test_app.get("/_boom_test")
    def trigger_error():
        raise RuntimeError("sensitive internal traceback detail")

    client = TestClient(test_app, raise_server_exceptions=False)
    response = client.get("/_boom_test")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "sensitive internal" not in response.text
