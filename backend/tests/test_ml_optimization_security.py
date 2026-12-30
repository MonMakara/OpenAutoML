"""Step 25 security audit & hardening regression tests for hyperparameter optimization (AML-080)."""

import ast
import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from pydantic import ValidationError
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.optimization.common import OptimizationMethod, OptimizationProfile
from app.ml_engine.optimization.config import (
    OptimizationRunConfig,
    resolve_and_validate_optimization_config,
)
from app.ml_engine.optimization.exceptions import OptimizationConfigError, SearchSpaceError
from app.ml_engine.optimization.search_spaces import apply_search_space_override
from app.services.optimization_service import _neutralize_csv_cell
from app.services.training_artifact_store import TrainingArtifactStore

_OPT_ENGINE_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "optimization"
_FORBIDDEN_IMPORTS = {
    "pickle",
    "joblib",
    "subprocess",
    "fastapi",
    "starlette",
    "sqlalchemy",
    "requests",
    "urllib",
    "socket",
    "http",
}
_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "system", "popen"}


def test_static_ast_security_boundary_on_optimization_engine() -> None:
    """ml_engine/optimization must be pure Python/ML: zero eval/exec/pickle/joblib/subprocess/web/DB."""
    py_files = sorted(_OPT_ENGINE_DIR.rglob("*.py"))
    assert len(py_files) >= 12
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in _FORBIDDEN_IMPORTS, (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in _FORBIDDEN_IMPORTS, (
                    f"Forbidden import-from '{node.module}' in {py_file.name}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in _FORBIDDEN_CALLS, (
                        f"Forbidden call '{node.func.id}' in {py_file.name}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in _FORBIDDEN_CALLS, (
                        f"Forbidden attribute call '{node.func.attr}' in {py_file.name}"
                    )


def test_untrusted_inputs_bounds_cross_task_and_formula_neutralization() -> None:
    # 1. Invalid model IDs (path traversal / shell / dotted import)
    for bad_id in ("os.system", "../etc/passwd", "ridge;rm -rf /", "a b"):
        with pytest.raises(ValidationError):
            OptimizationRunConfig(model_ids=[bad_id])

    # 2. Extreme resource limits rejected by Pydantic hard caps
    with pytest.raises(ValidationError):
        OptimizationRunConfig(max_trials=10_000, model_ids=["ridge_regressor"])
    with pytest.raises(ValidationError):
        OptimizationRunConfig(max_grid_combinations=99_999, model_ids=["ridge_regressor"])
    with pytest.raises(ValidationError):
        OptimizationRunConfig(max_duration_seconds=999_999, model_ids=["ridge_regressor"])
    with pytest.raises(ValidationError):
        OptimizationRunConfig(max_cpu_workers=128, model_ids=["ridge_regressor"])
    with pytest.raises(ValidationError):
        OptimizationRunConfig(baseline_constant=float("nan"), model_ids=["ridge_regressor"])

    # 3. Unknown extra config keys rejected (extra="forbid")
    with pytest.raises(ValidationError):
        OptimizationRunConfig.model_validate({"model_ids": ["ridge_regressor"], "exec": "1+1"})

    # 4. Malicious search space override: unknown param, invalid distribution, out-of-bounds, NaN
    with pytest.raises(SearchSpaceError):
        apply_search_space_override("ridge_regressor", {"__init__": {"low": 0.1, "high": 1.0}})
    with pytest.raises(SearchSpaceError):
        apply_search_space_override("ridge_regressor", {"alpha": {"distribution": "eval"}})
    with pytest.raises(SearchSpaceError):
        apply_search_space_override("ridge_regressor", {"alpha": {"low": -5.0, "high": 1.0}})
    with pytest.raises(SearchSpaceError):
        apply_search_space_override(
            "ridge_regressor", {"alpha": {"low": float("nan"), "high": 1.0}}
        )

    # 5. Cross-task attacks rejected
    cfg_reg_model = OptimizationRunConfig(
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["ridge_regressor"],
    )
    with pytest.raises(OptimizationConfigError):
        resolve_and_validate_optimization_config(
            cfg_reg_model, problem_type="binary_classification"
        )

    cfg_cls_transform = OptimizationRunConfig(
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["logistic_regression"],
        target_transform={"method": "log1p"},
    )
    with pytest.raises(OptimizationConfigError):
        resolve_and_validate_optimization_config(
            cfg_cls_transform, problem_type="binary_classification"
        )

    # 6. CSV formula neutralization across all 6 trigger prefixes
    for prefix in ("=", "+", "-", "@", "\t", "\r"):
        neutralized = _neutralize_csv_cell(f"{prefix}1+1")
        assert neutralized.startswith(f"'{prefix}")


def test_api_path_traversal_sqli_zero_path_leakage_and_tampered_artifact_rejection(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'sec_opt.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=tmp_path / "storage", database_url=db_url))

    with TestClient(app, raise_server_exceptions=False) as client:
        # Path traversal / SQLi in run_id & model_id endpoints -> clean 422/404, no traceback
        for bad in ("' OR 1=1 --", "..%2F..%2Fetc%2Fpasswd", "not-a-uuid"):
            r = client.get(f"/api/optimization/runs/{bad}")
            assert r.status_code in (404, 422)
            assert "Traceback" not in r.text
            assert str(tmp_path) not in r.text

        for bad_model in ("os.system", "eval;ls", "..%2Fsecret"):
            r = client.get(f"/api/ml/models/{bad_model}/search-space")
            assert r.status_code in (404, 422)
            assert "Traceback" not in r.text

        # Create dataset, experiment, split, run optimization & refit
        rng = np.random.default_rng(31)
        df = pd.DataFrame(
            {
                "x1": rng.normal(0, 1, size=60),
                "x2": rng.normal(0, 1, size=60),
                "target": rng.integers(0, 2, size=60),
            }
        )
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        ds_id = client.post(
            "/api/datasets/upload",
            files={"file": ("sec.csv", buf.getvalue(), "text/csv")},
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Sec Cls Exp",
                    "target_column": "target",
                    "problem_type": "binary_classification",
                    "selected_features": ["x1", "x2"],
                    "split": {"strategy": "stratified", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {"primary_metric": "f1"},
                },
            },
        ).json()["id"]
        assert client.post(f"/api/experiments/{exp_id}/split").status_code == 201

        run_id = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "Sec Run",
                    "profile": "custom",
                    "method": "grid_search",
                    "model_ids": ["logistic_regression"],
                    "search_spaces": {
                        "logistic_regression": {
                            "C": {"grid_values": [0.5, 1.0]},
                            "solver": {"choices": ["lbfgs"], "grid_values": ["lbfgs"]},
                        }
                    },
                    "include_default_reference": False,
                    "include_baseline": False,
                    "max_trials": 4,
                    "max_trials_per_model": 4,
                    "max_grid_combinations": 10,
                },
            },
        ).json()["id"]

        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/optimization/runs/{run_id}/status").json()
            if st["status"] == "completed":
                break
            time.sleep(0.15)
        assert st["status"] == "completed"

        results = client.get(f"/api/optimization/runs/{run_id}/results")
        assert results.status_code == 200
        assert "storage_key" not in results.text
        assert str(tmp_path) not in results.text

        best_tid = results.json()["best_trial_id"]
        refit_res = client.post(
            f"/api/optimization/runs/{run_id}/refit",
            json={"trial_id": best_tid, "include_validation_in_refit": False},
        )
        assert refit_res.status_code == 201
        assert "storage_key" not in refit_res.text
        assert str(tmp_path) not in refit_res.text
        artifact_id = refit_res.json()["id"]
        expected_sha = refit_res.json()["sha256_checksum"]

        # Tamper with stored artifact file on disk -> SHA-256 verification must block joblib.load()
        models_dir = tmp_path / "storage" / "models"
        joblib_files = list(models_dir.rglob("*.joblib"))
        assert len(joblib_files) >= 1
        target_file = joblib_files[0]
        target_file.write_bytes(b"TAMPERED_MALICIOUS_PAYLOAD")

        store = TrainingArtifactStore(app.state.storage_service)
        rel_key = target_file.relative_to(models_dir).as_posix()
        with pytest.raises(Exception, match="checksum|integrity|tampered"):
            store.load_verified_artifact(storage_key=rel_key, expected_sha256=expected_sha)

        # Verify JSON export also never leaks storage paths
        exp_json = client.get(f"/api/optimization/runs/{run_id}/export?format=json")
        assert exp_json.status_code == 200
        parsed = json.loads(exp_json.text)
        assert parsed["optimization_run_id"] == run_id
        assert artifact_id not in str(tmp_path)
        assert "storage_key" not in exp_json.text
        assert str(tmp_path) not in exp_json.text
