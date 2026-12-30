"""Security regression tests for Milestone 4 preprocessing execution, import, and API boundaries."""

import ast
import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


@pytest.fixture()
def sec_prep_env(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'sec_prep.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client, storage_dir


def test_preprocessing_ml_engine_has_no_unsafe_calls_or_web_imports() -> None:
    prep_dir = Path(__file__).resolve().parents[1] / "app" / "ml_engine" / "preprocessing"
    forbidden_imports = {"fastapi", "starlette", "sqlalchemy", "pickle", "joblib", "subprocess"}
    forbidden_calls = {"eval", "exec", "__import__", "compile"}

    py_files = list(prep_dir.glob("*.py"))
    assert len(py_files) >= 12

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


def test_preprocessing_blocks_dos_injection_traversal_and_preserves_original_file(
    sec_prep_env,
) -> None:
    _, client, storage_dir = sec_prep_env
    payload = b"age,city,label\n25,Austin,no\n35,Denver,yes\n45,Boston,no\n"
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("sec_data.csv", payload, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    stored_file = list((storage_dir / "datasets").glob("*"))[0]
    sha_before = hashlib.sha256(stored_file.read_bytes()).hexdigest()

    # Path traversal & SQLi-like IDs rejected cleanly without leaking paths.
    for bad_id in ["../../etc/passwd", "' OR '1'='1", "not-a-uuid"]:
        res = client.get(f"/api/datasets/{bad_id}/preprocessing/options")
        assert res.status_code in (404, 422)
        assert str(storage_dir) not in res.text

    # Deeply nested JSON params rejected (> depth 6).
    nested: dict = {"a": 1}
    for _ in range(10):
        nested = {"nest": nested}
    deep_res = client.post(
        f"/api/datasets/{ds_id}/preprocessing/validate",
        json={
            "config": {
                "name": "Deep Nest",
                "steps": [
                    {
                        "id": "s1",
                        "category": "scaling",
                        "operation": "standard_scale",
                        "columns": ["age"],
                        "params": nested,
                    }
                ],
            }
        },
    )
    assert deep_res.status_code == 422

    # Excess step count (> 30) rejected.
    many_steps = [
        {"id": f"s{i}", "category": "scaling", "operation": "no_scaling", "columns": ["age"]}
        for i in range(35)
    ]
    too_many = client.post(
        f"/api/datasets/{ds_id}/preprocessing/validate",
        json={"config": {"name": "Too Many", "steps": many_steps}},
    )
    assert too_many.status_code == 422

    # Header injection resistance on config export.
    created = client.post(
        f"/api/datasets/{ds_id}/preprocessing/configurations",
        json={
            "config": {
                "name": 'Evil "Name"\r\nX-Injected: 1',
                "target_column": "label",
                "steps": [
                    {
                        "id": "s1",
                        "category": "scaling",
                        "operation": "standard_scale",
                        "columns": ["age"],
                    }
                ],
            }
        },
    )
    assert created.status_code == 201
    cfg_id = created.json()["id"]
    exp = client.get(f"/api/preprocessing/configurations/{cfg_id}/export")
    assert exp.status_code == 200
    assert "\r" not in exp.headers["content-disposition"]
    assert "\n" not in exp.headers["content-disposition"]
    assert exp.headers["x-content-type-options"] == "nosniff"
    assert str(storage_dir) not in exp.text

    # Original file remains bit-for-bit identical.
    assert hashlib.sha256(stored_file.read_bytes()).hexdigest() == sha_before
