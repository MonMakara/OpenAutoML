"""Security regression tests for Exploratory Data Analysis inputs, boundaries, and exports."""

import ast
import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.eda.exporter import sanitize_csv_cell


@pytest.fixture()
def sec_env(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'sec_eda.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client, storage_dir


def test_eda_ml_engine_has_no_unsafe_calls_or_web_framework_imports() -> None:
    eda_dir = Path(__file__).resolve().parents[1] / "app" / "ml_engine" / "eda"
    forbidden_imports = {"fastapi", "starlette", "sqlalchemy", "pickle", "joblib", "subprocess"}
    forbidden_calls = {"eval", "exec", "__import__"}

    py_files = list(eda_dir.glob("*.py"))
    assert len(py_files) >= 8

    for file_path in py_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_imports, f"{file_path.name} imports {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_imports, f"{file_path.name} imports {root}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, f"{file_path.name} calls {node.func.id}"


def test_eda_rejects_traversal_bounds_and_preserves_original_file_checksum(sec_env) -> None:
    app, client, storage_dir = sec_env
    payload = (
        b"<b>metric</b>,notes,label\n"
        b"10,<script>alert(1)</script>,yes\n"
        b"20,safe_text,no\n"
        b"30,=SUM(A1:A2),yes\n"
        b"40,another,no\n"
    )
    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("untrusted.csv", payload, "text/csv")},
    )
    assert upload.status_code == 201
    ds_id = upload.json()["id"]

    # Rename dataset with quotes/special chars to verify header safety on export.
    rename = client.patch(
        f"/api/datasets/{ds_id}",
        json={"display_name": 'Report "Evil"; filename=pwned'},
    )
    assert rename.status_code == 200

    # Snapshot SHA-256 of the stored dataset file on disk.
    stored_files = list((storage_dir / "datasets").glob("*"))
    assert len(stored_files) == 1
    before_sha = hashlib.sha256(stored_files[0].read_bytes()).hexdigest()

    # Path traversal and invalid IDs rejected safely.
    for bad_id in ["../../etc/passwd", "..%2F..%2Fetc%2Fpasswd", "invalid-id"]:
        resp = client.get(f"/api/datasets/{bad_id}/eda/overview")
        assert resp.status_code in (404, 422)
        assert str(storage_dir) not in resp.text

    # Oversized resource bounds rejected.
    assert (
        client.post(
            f"/api/datasets/{ds_id}/eda/univariate",
            json={"column": "<b>metric</b>", "bins": 1000},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/datasets/{ds_id}/eda/univariate",
            json={"column": "<b>metric</b>", "percentiles": [-5.0]},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/datasets/{ds_id}/eda/bivariate",
            json={"x_column": "<b>metric</b>", "y_column": "label", "max_points": 999999},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/datasets/{ds_id}/eda/correlation",
            json={"method": "pearson", "max_columns": 200},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/datasets/{ds_id}/eda/outliers",
            json={"iqr_multiplier": 50.0},
        ).status_code
        == 422
    )

    # Export headers must not allow filename injection or MIME sniffing.
    exp = client.post(f"/api/datasets/{ds_id}/eda/export", json={"format": "csv"})
    assert exp.status_code == 200
    disp = exp.headers["content-disposition"]
    assert disp.startswith('attachment; filename="')
    assert disp.count('"') == 2
    assert "\n" not in disp and "\r" not in disp
    assert exp.headers["x-content-type-options"] == "nosniff"
    assert str(storage_dir) not in exp.text

    # Exercise all remaining endpoints and verify original dataset file is byte-for-byte unchanged.
    assert client.get(f"/api/datasets/{ds_id}/eda/overview").status_code == 200
    assert client.post(f"/api/datasets/{ds_id}/eda/missing-values", json={}).status_code == 200
    assert client.post(f"/api/datasets/{ds_id}/eda/outliers", json={}).status_code == 200
    assert (
        client.post(
            f"/api/datasets/{ds_id}/eda/target", json={"target_column": "label"}
        ).status_code
        == 200
    )
    assert client.post(f"/api/datasets/{ds_id}/eda/insights", json={}).status_code == 200

    after_sha = hashlib.sha256(stored_files[0].read_bytes()).hexdigest()
    assert after_sha == before_sha


def test_csv_formula_cell_sanitization_covers_newline_prefix() -> None:
    assert sanitize_csv_cell("\n=CMD|'/C calc'!A0") == "'\n=CMD|'/C calc'!A0"
