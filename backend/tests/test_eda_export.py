"""Tests for downloadable JSON and formula-safe CSV EDA report exports."""

import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.eda.exporter import build_safe_export_filename, sanitize_csv_cell


@pytest.fixture()
def export_client(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'test_export.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_csv_formula_neutralization_and_safe_filename() -> None:
    assert sanitize_csv_cell("=SUM(A1:A10)") == "'=SUM(A1:A10)"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("-2+3") == "'-2+3"
    assert sanitize_csv_cell("@HYPERLINK(1)") == "'@HYPERLINK(1)"
    assert sanitize_csv_cell("\t=cmd") == "'\t=cmd"
    assert sanitize_csv_cell("  =1+1") == "'  =1+1"
    assert sanitize_csv_cell("normal_text") == "normal_text"
    assert sanitize_csv_cell(42.5) == "42.5"

    assert build_safe_export_filename("../../evil name!.csv", "json").endswith("-eda-report.json")
    assert "/" not in build_safe_export_filename("../../evil", "csv")


def test_eda_export_json_and_csv_endpoints_protect_against_formula_injection(
    export_client: TestClient,
) -> None:
    # Include formula-like column header and category value to verify CSV export neutralization.
    csv_payload = (
        b"=CMD|'/C calc'!A0,score,label\n"
        b'10,100,=HYPERLINK("http://evil")\n'
        b'20,200,=HYPERLINK("http://evil")\n'
        b"30,300,safe\n"
        b"40,400,safe\n"
    )
    upload = export_client.post(
        "/api/datasets/upload",
        files={"file": ("formula_test.csv", csv_payload, "text/csv")},
    )
    assert upload.status_code == 201
    dataset_id = upload.json()["id"]

    # JSON export
    json_res = export_client.post(
        f"/api/datasets/{dataset_id}/eda/export",
        json={"format": "json", "target_column": "label"},
    )
    assert json_res.status_code == 200
    assert json_res.headers["x-content-type-options"] == "nosniff"
    assert "attachment; filename=" in json_res.headers["content-disposition"]
    report = json.loads(
        json_res.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))
    )
    assert report["raw_data_excluded"] is True
    assert report["dataset"]["id"] == dataset_id
    assert report["dataset"]["row_count"] == 4
    assert report["target_exploration"]["target_column"] == "label"
    assert "insights" in report

    # CSV export
    csv_res = export_client.post(
        f"/api/datasets/{dataset_id}/eda/export",
        json={"format": "csv"},
    )
    assert csv_res.status_code == 200
    assert csv_res.headers["x-content-type-options"] == "nosniff"
    assert csv_res.headers["content-type"].startswith("text/csv")

    rows = list(csv.DictReader(io.StringIO(csv_res.text)))
    assert len(rows) == 3  # 3 columns summarized, never raw dataset rows
    col_names = [r["column_name"] for r in rows]
    assert any(name.startswith("'=CMD") for name in col_names)
    label_row = next(r for r in rows if r["column_name"] == "label")
    assert label_row["most_frequent_value"].startswith("'=HYPERLINK")
