"""Step 23: Security audit & hardening regression tests for numerical model execution (AML-070)."""

import ast
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app

REGRESSION_PKG_DIR = (
    Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "training" / "regression"
)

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
def reg_sec_client(tmp_path: Path) -> tuple[TestClient, Path]:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'reg_sec.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, storage_dir


def test_regression_ml_package_static_ast_security_audit() -> None:
    """Pure ml_engine.training.regression modules never use eval/exec/pickle/joblib/web/DB."""
    py_files = sorted(REGRESSION_PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 8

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


def test_regression_api_blocks_malicious_params_cross_task_and_unsafe_transforms(
    reg_sec_client: tuple[TestClient, Path],
) -> None:
    client, storage_dir = reg_sec_client

    # Seed one regression experiment and one classification experiment
    reg_rows = ["x1,price"] + [f"{i},{10.0 + i * 1.5}" for i in range(45)]
    ds_reg = client.post(
        "/api/datasets/upload",
        files={"file": ("sec_reg.csv", ("\n".join(reg_rows) + "\n").encode(), "text/csv")},
    ).json()
    exp_reg = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_reg["id"],
            "config": {
                "name": "Sec Reg",
                "target_column": "price",
                "problem_type": "regression",
                "selected_features": ["x1"],
                "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                "metrics": {"primary_metric": "rmse", "additional_metrics": [], "averaging": None},
            },
        },
    ).json()

    cls_rows = ["x1,y"] + [f"{i},{i % 2}" for i in range(45)]
    ds_cls = client.post(
        "/api/datasets/upload",
        files={"file": ("sec_cls.csv", ("\n".join(cls_rows) + "\n").encode(), "text/csv")},
    ).json()
    exp_cls = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_cls["id"],
            "config": {
                "name": "Sec Cls",
                "target_column": "y",
                "problem_type": "binary_classification",
                "selected_features": ["x1"],
                "cross_validation": {
                    "enabled": True,
                    "strategy": "stratified_kfold",
                    "n_splits": 3,
                },
                "metrics": {"primary_metric": "f1"},
            },
        },
    ).json()

    malicious_payloads = [
        # Arbitrary Python expression / class path in model_id
        {
            "experiment_id": exp_reg["id"],
            "config": {
                "name": "Code Injection",
                "profile": "custom",
                "candidates": [{"model_id": "__import__('os').system"}],
            },
        },
        # Unknown target transform method
        {
            "experiment_id": exp_reg["id"],
            "config": {
                "name": "Bad Transform",
                "profile": "fast",
                "target_transform": {"method": "eval(y)"},
            },
        },
        # Excessively large tree count / runaway hyperparameter
        {
            "experiment_id": exp_reg["id"],
            "config": {
                "name": "Overflow Trees",
                "profile": "custom",
                "candidates": [
                    {
                        "model_id": "random_forest_regressor",
                        "hyperparameters": {"n_estimators": 999999},
                    }
                ],
            },
        },
        # Cross-task: regressor submitted to classification experiment
        {
            "experiment_id": exp_cls["id"],
            "config": {
                "name": "Cross Task Reg on Cls",
                "profile": "custom",
                "candidates": [{"model_id": "ridge_regressor"}],
            },
        },
        # Target transform submitted to classification experiment
        {
            "experiment_id": exp_cls["id"],
            "config": {
                "name": "Transform on Cls",
                "profile": "fast",
                "target_transform": {"method": "log1p"},
            },
        },
        # Classification baseline strategy submitted to regression experiment
        {
            "experiment_id": exp_reg["id"],
            "config": {
                "name": "Cls Baseline on Reg",
                "profile": "fast",
                "baseline_strategy": "most_frequent",
            },
        },
    ]

    for payload in malicious_payloads:
        res = client.post("/api/training/runs", json=payload)
        assert res.status_code == 422, f"Expected 422 for {payload}, got {res.status_code}"
        assert str(storage_dir) not in res.text
        assert "Traceback" not in res.text

    # Reject non-finite baseline constant in raw JSON string
    raw_nan = client.post(
        "/api/training/runs",
        content=(
            f'{{"experiment_id":"{exp_reg["id"]}","config":'
            '{"name":"Inf Const","profile":"fast","baseline_strategy":"constant",'
            '"baseline_constant":1e500}}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert raw_nan.status_code == 422

    # Verify arbitrary model upload / import endpoints do not exist
    assert client.post("/api/models/import").status_code in (404, 405)
    assert client.post("/api/models/upload").status_code in (404, 405)
