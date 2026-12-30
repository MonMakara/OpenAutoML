"""Backend portability, formula-safe CSV export & safe config import tests (Step 23 / AML-080)."""

import csv
import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    db_url = f"sqlite:///{tmp_path / 'test_portability.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    app = create_app(settings=settings)
    return TestClient(app, raise_server_exceptions=False)


def _create_ready_experiment(client: TestClient) -> str:
    rng = np.random.default_rng(19)
    n = 60
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    y = 2.0 * x1 - 1.5 * x2 + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("port.csv", buf.getvalue(), "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    exp = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_id,
            "config": {
                "name": "Portability Exp",
                "target_column": "target",
                "problem_type": "regression",
                "selected_features": ["x1", "x2"],
                "split": {"strategy": "random", "test_size": 0.2, "random_state": 42},
                "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                "metrics": {
                    "primary_metric": "rmse",
                    "additional_metrics": ["mae", "r2"],
                    "averaging": None,
                },
            },
        },
    )
    assert exp.status_code == 201, exp.text
    exp_id = exp.json()["id"]
    sp = client.post(f"/api/experiments/{exp_id}/split")
    assert sp.status_code == 201, sp.text
    return exp_id


def _wait_terminal(client: TestClient, run_id: str, timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get(f"/api/optimization/runs/{run_id}/status").json()
        if st["status"] in {"completed", "partially_completed", "failed", "cancelled"}:
            return st
        time.sleep(0.15)
    raise TimeoutError("Optimization run did not terminate in time")


def test_csv_formula_injection_neutralization_and_json_portability(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        exp_id = _create_ready_experiment(client)

        # Submit with formula-injection payload in run name
        sub = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "=CMD|' /C calc'!A0",
                    "profile": "custom",
                    "method": "grid_search",
                    "model_ids": ["ridge_regressor"],
                    "search_spaces": {"ridge_regressor": {"alpha": {"grid_values": [0.1, 1.0]}}},
                    "include_default_reference": False,
                    "include_baseline": False,
                    "max_trials": 4,
                    "max_trials_per_model": 4,
                    "max_grid_combinations": 10,
                },
            },
        )
        assert sub.status_code == 201, sub.text
        run_id = sub.json()["id"]
        st = _wait_terminal(client, run_id)
        assert st["status"] == "completed"

        # Verify CSV export neutralizes leading '=' formula character
        csv_resp = client.get(f"/api/optimization/runs/{run_id}/export?format=csv")
        assert csv_resp.status_code == 200
        assert csv_resp.headers["x-content-type-options"] == "nosniff"
        rows = list(csv.reader(io.StringIO(csv_resp.text)))
        assert len(rows) >= 2
        assert any(cell.startswith("'=") for cell in rows[1])

        # Verify JSON export is portable and leaks zero storage paths
        json_resp = client.get(f"/api/optimization/runs/{run_id}/export?format=json")
        assert json_resp.status_code == 200
        payload = json.loads(json_resp.text)
        assert "storage_key" not in json_resp.text
        assert str(tmp_path) not in json_resp.text
        assert payload["optimization_run_id"] == run_id
        portable_cfg = payload["portable_config"]["config"]

        # Re-validate exported config cleanly via import endpoint
        imp_ok = client.post(
            "/api/optimization/configs/validate-import",
            json={"problem_type": "regression", "config": portable_cfg},
        )
        assert imp_ok.status_code == 200, imp_ok.text
        assert imp_ok.json()["valid"] is True

        # Reject cross-task import (regression config imported as binary_classification)
        imp_bad = client.post(
            "/api/optimization/configs/validate-import",
            json={"problem_type": "binary_classification", "config": portable_cfg},
        )
        assert imp_bad.status_code == 422

        # Reject unknown/malicious extra fields in import
        bad_cfg = dict(portable_cfg)
        bad_cfg["__import__"] = "os"
        imp_extra = client.post(
            "/api/optimization/configs/validate-import",
            json={"problem_type": "regression", "config": bad_cfg},
        )
        assert imp_extra.status_code == 422
