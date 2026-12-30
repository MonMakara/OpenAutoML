"""Step 23: Security audit & regression tests for classification training & artifacts (AML-060)."""

import ast
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app

TRAINING_PKG_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "training"

FORBIDDEN_IMPORTS = {
    "pickle",
    "joblib",
    "subprocess",
    "fastapi",
    "starlette",
    "sqlalchemy",
    "alembic",
    "shutil",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}


@pytest.fixture()
def train_sec_client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'train_sec.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir


def test_ml_training_package_static_ast_security_audit() -> None:
    """Pure ml_engine.training modules must never invoke eval/exec/pickle/joblib/subprocess/web/DB."""
    py_files = sorted(TRAINING_PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 12

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_IMPORTS, (
                        f"Forbidden import '{root}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_IMPORTS, (
                    f"Forbidden import-from '{root}' in {py_file.name}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in FORBIDDEN_CALLS, (
                    f"Forbidden call '{node.func.id}' in {py_file.name}"
                )


def test_reject_untrusted_model_paths_extra_fields_and_sqli_ids(
    train_sec_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = train_sec_client

    # Path traversal and SQLi-shaped run/candidate IDs never leak OS paths or tracebacks.
    bad_ids = ["../../etc/passwd", "' OR 1=1 --", "bad;DROP TABLE training_runs"]
    for bad in bad_ids:
        for url in (
            f"/api/training/runs/{bad}",
            f"/api/training/runs/{bad}/status",
            f"/api/training/runs/{bad}/results",
            f"/api/training/runs/{bad}/candidates",
        ):
            r = client.get(url)
            assert r.status_code in (404, 422)
            assert str(storage_dir) not in r.text
            assert "Traceback" not in r.text

    # Arbitrary class path or extra field blocked at schema level.
    for payload in (
        {
            "experiment_id": "00000000-0000-4000-8000-000000000001",
            "config": {
                "name": "Class Path Attack",
                "profile": "custom",
                "candidates": [{"model_id": "os.system"}],
            },
        },
        {
            "experiment_id": "00000000-0000-4000-8000-000000000001",
            "config": {
                "name": "Extra Attack",
                "profile": "fast",
                "exec_cmd": "whoami",
            },
        },
        {
            "experiment_id": "00000000-0000-4000-8000-000000000001",
            "config": {
                "name": "Runaway Duration",
                "profile": "fast",
                "max_training_duration_seconds": 999999,
            },
        },
    ):
        r = client.post("/api/training/runs", json=payload)
        assert r.status_code == 422
        assert str(storage_dir) not in r.text

    # No arbitrary model import/upload endpoint exists in Milestone 6.
    assert client.post("/api/models/import").status_code in (404, 405)
