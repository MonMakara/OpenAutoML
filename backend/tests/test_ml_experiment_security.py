"""Step 25A: Security hardening and regression tests for ML experiment configuration (AML-050)."""

import ast
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app

EXPERIMENTS_PKG_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "experiments"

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
def sec_client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'sec_exp.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir


def _upload_sample(client: TestClient) -> str:
    csv_text = "x1,x2,y\n" + "\n".join(f"{i},{i * 3},{i % 2}" for i in range(1, 41)) + "\n"
    res = client.post(
        "/api/datasets/upload",
        files={"file": ("sec_sample.csv", csv_text.encode("utf-8"), "text/csv")},
    )
    assert res.status_code == 201
    return res.json()["id"]


def test_ml_experiments_package_static_ast_security_audit() -> None:
    """Ensure pure ml_engine.experiments modules never use dynamic code exec, pickle, or web/DB layers."""
    py_files = sorted(EXPERIMENTS_PKG_DIR.glob("*.py"))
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


def test_reject_extra_fields_and_excessive_resource_or_cv_bounds(
    sec_client: tuple[TestClient, Path],
) -> None:
    client, _ = sec_client
    ds_id = _upload_sample(client)

    # Extra unknown field forbidden by strict Pydantic schema.
    res_extra = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Injected Extra",
                "target_column": "y",
                "problem_type": "binary_classification",
                "malicious_code": "__import__('os').system('id')",
            },
        },
    )
    assert res_extra.status_code == 422

    # Excessive CV folds (> 20) rejected.
    res_folds = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Too Many Folds",
                "target_column": "y",
                "problem_type": "binary_classification",
                "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 999},
            },
        },
    )
    assert res_folds.status_code == 422

    # Excessive CV repeats (> 10) rejected.
    res_repeats = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Too Many Repeats",
                "target_column": "y",
                "problem_type": "binary_classification",
                "cross_validation": {
                    "enabled": True,
                    "strategy": "repeated_kfold",
                    "n_splits": 5,
                    "n_repeats": 50,
                },
            },
        },
    )
    assert res_repeats.status_code == 422

    # Excessive resource budget rejected.
    res_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Runaway Resources",
                "target_column": "y",
                "problem_type": "binary_classification",
                "resources": {
                    "profile": "custom",
                    "max_training_duration_seconds": 999999,
                    "max_cpu_workers": 128,
                    "memory_budget_mb": 999999,
                    "max_candidate_models": 500,
                },
            },
        },
    )
    assert res_res.status_code == 422


def test_reject_path_traversal_and_sqli_identifiers_without_leaking_paths(
    sec_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = sec_client
    bad_ids = [
        "../../etc/passwd",
        "' OR 1=1 --",
        "not-a-uuid;DROP TABLE experiments",
    ]
    for bad_id in bad_ids:
        for url in (
            f"/api/experiments/{bad_id}",
            f"/api/experiments/{bad_id}/split",
            f"/api/experiments/{bad_id}/snapshots",
        ):
            r = client.get(url)
            assert r.status_code in (404, 422)
            assert str(storage_dir) not in r.text
            assert "Traceback" not in r.text


def test_no_filesystem_paths_exposed_and_tampered_manifest_detected_and_cleaned_on_delete(
    sec_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = sec_client
    ds_id = _upload_sample(client)

    exp_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Security Lifecycle",
                "target_column": "y",
                "problem_type": "binary_classification",
                "selected_features": ["x1", "x2"],
            },
        },
    )
    assert exp_res.status_code == 201
    exp_id = exp_res.json()["id"]

    split_res = client.post(f"/api/experiments/{exp_id}/split")
    assert split_res.status_code == 201
    snap_res = client.post(f"/api/experiments/{exp_id}/snapshot")
    assert snap_res.status_code == 201

    # No OS paths leaked in any API response.
    for payload_text in (exp_res.text, split_res.text, snap_res.text):
        assert str(storage_dir) not in payload_text
        assert str(storage_dir.parent) not in payload_text
        assert "manifest_storage_key" not in payload_text

    # No fake /train endpoint exists in Milestone 5.
    fake_train = client.post(f"/api/experiments/{exp_id}/train")
    assert fake_train.status_code in (404, 405)

    # Locate manifest file on disk, tamper with it, and confirm integrity check blocks reuse.
    report_files = list((storage_dir / "reports").glob("*.json"))
    assert len(report_files) == 1
    manifest_file = report_files[0]
    manifest_file.write_text('{"tampered": true}', encoding="utf-8")

    tampered_get = client.get(f"/api/experiments/{exp_id}/split")
    assert tampered_get.status_code == 422
    assert "checksum verification failed" in tampered_get.text.lower()
    assert str(storage_dir) not in tampered_get.text

    # Deleting the experiment cleans up the manifest file on disk while preserving the dataset.
    del_res = client.delete(f"/api/experiments/{exp_id}")
    assert del_res.status_code == 200
    assert not manifest_file.exists()
    assert client.get(f"/api/datasets/{ds_id}").status_code == 200
