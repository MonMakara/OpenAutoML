"""Step 22 integration tests: All Model Evaluation & Comparison REST API endpoints (AML-090)."""

import io
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


def _poll_status(client: TestClient, url: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = client.get(url).json()
        if st["status"] in {
            "completed",
            "partially_completed",
            "failed",
            "cancelled",
            "interrupted",
        }:
            return st
        time.sleep(0.15)
    raise TimeoutError(f"Timed out polling {url}")


def test_evaluation_api_classification_lifecycle_idempotency_compare_and_reports(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'eval_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=tmp_path / "storage", database_url=db_url))

    with TestClient(app, raise_server_exceptions=False) as client:
        rng = np.random.default_rng(77)
        n = 80
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        y = (1.5 * x1 - 1.2 * x2 + rng.normal(0, 0.3, n) > 0).astype(int)
        buf = io.BytesIO()
        pd.DataFrame({"x1": x1, "x2": x2, "target": y}).to_csv(buf, index=False)

        ds_id = client.post(
            "/api/datasets/upload",
            files={"file": ("cls_eval.csv", buf.getvalue(), "text/csv")},
        ).json()["id"]

        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Eval API Cls",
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
        split_id = client.post(f"/api/experiments/{exp_id}/split").json()["split_id"]

        # Train & refit a candidate to obtain a trusted internal artifact
        tr_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "Eval API Train",
                    "profile": "custom",
                    "include_baseline": True,
                    "candidates": [{"model_id": "logistic_regression", "hyperparameters": {}}],
                },
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/training/runs/{tr_id}/status")["status"] == "completed"
        tr_res = client.get(f"/api/training/runs/{tr_id}/results").json()
        cand_id = next(c["id"] for c in tr_res["candidates"] if not c["is_baseline"])
        art_id = client.post(
            f"/api/training/runs/{tr_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        # 1. Check prior test usage (0 before first evaluation)
        usage0 = client.get(f"/api/evaluations/test-usage?dataset_id={ds_id}&split_id={split_id}")
        assert usage0.status_code == 200
        assert usage0.json()["previously_evaluated"] is False

        # 2. Unconfirmed held-out evaluation rejected (422)
        unconf = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": False,
            },
        )
        assert unconf.status_code == 422

        # 3. Submit confirmed held-out evaluation -> 201 Created
        sub = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        )
        assert sub.status_code == 201, sub.text
        eval_id = sub.json()["id"]

        st = _poll_status(client, f"/api/evaluations/{eval_id}/status")
        assert st["status"] == "completed"
        assert st["is_immutable"] is True

        # 4. Equivalent duplicate submission returns 200 OK with reused_existing=True!
        dup = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        )
        assert dup.status_code == 200
        assert dup.json()["id"] == eval_id
        assert dup.json()["reused_existing"] is True

        # 5. Inspect all classification endpoints & verify regression-only endpoint returns 422
        assert client.get(f"/api/evaluations/{eval_id}").status_code == 200
        assert "storage_key" not in client.get(f"/api/evaluations/{eval_id}").text
        assert client.get(f"/api/evaluations/{eval_id}/metrics").status_code == 200
        assert client.get(f"/api/evaluations/{eval_id}/diagnostics").status_code == 200
        assert client.get(f"/api/evaluations/{eval_id}/confusion-matrix").status_code == 200
        assert client.get(f"/api/evaluations/{eval_id}/roc").status_code == 200
        assert client.get(f"/api/evaluations/{eval_id}/precision-recall").status_code == 200
        assert client.get(f"/api/evaluations/{eval_id}/calibration").status_code == 200
        thr_res = client.get(f"/api/evaluations/{eval_id}/threshold-analysis")
        assert thr_res.status_code == 200
        assert thr_res.json()["selection_allowed"] is False
        assert client.get(f"/api/evaluations/{eval_id}/errors").status_code == 200
        assert client.get(f"/api/evaluations/{eval_id}/residuals").status_code == 422

        # 6. Compare endpoint separates dev training run from held-out final evaluation
        comp = client.post(
            "/api/evaluations/compare",
            json={"training_run_ids": [tr_id], "evaluation_ids": [eval_id]},
        )
        assert comp.status_code == 200
        assert len(comp.json()["comparison_groups"]) == 1
        assert len(comp.json()["held_out_reports"]) == 1

        # 7. Download reports in all 4 formats
        for fmt in ("json", "csv", "html", "markdown"):
            rep = client.get(f"/api/evaluations/{eval_id}/report?format={fmt}")
            assert rep.status_code == 200
            assert rep.headers["x-content-type-options"] == "nosniff"
            assert str(tmp_path) not in rep.text

        # 8. Test-usage now reports 1 prior evaluation on this split
        usage1 = client.get(
            f"/api/evaluations/test-usage?dataset_id={ds_id}&split_id={split_id}"
        ).json()
        assert usage1["previously_evaluated"] is True
        assert usage1["prior_evaluation_count"] == 1
