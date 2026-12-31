"""Step 16: API and service integration tests for the independent Explainability router."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.api.explainability import router as explainability_router
from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def _make_app_with_xai(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'xai_api.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=tmp_path / "storage", database_url=db_url))
    # Phase 10A mounts the independent router in tests without modifying shared app/api/router.py
    app.include_router(explainability_router)
    return app


def _poll_training(client: TestClient, run_id: str) -> dict:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        res = client.get(f"/api/training/runs/{run_id}/status").json()
        if res["status"] in TERMINAL_RUN_STATUSES:
            return res
        time.sleep(0.15)
    raise AssertionError("Training timed out")


def test_explainability_api_endpoints_end_to_end(tmp_path: Path) -> None:
    app = _make_app_with_xai(tmp_path)
    rows = ["f1,f2,target"] + [
        f"{float(i)},{float(i * 2)},{'yes' if i >= 15 else 'no'}" for i in range(30)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        # 1. Methods catalog
        m_res = client.get("/api/explainability/methods")
        assert m_res.status_code == 200
        assert any(m["id"] == "permutation_importance" for m in m_res.json()["methods"])

        # 2. Upload, create experiment, split, train & refit logistic_regression
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("xai.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "XAI Exp",
                    "target_column": "target",
                    "problem_type": "binary_classification",
                    "selected_features": ["f1", "f2"],
                    "split": {
                        "mode": "train_validation_test",
                        "strategy": "stratified",
                        "train_size": 0.6,
                        "validation_size": 0.2,
                        "test_size": 0.2,
                        "random_state": 42,
                    },
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {
                        "primary_metric": "f1",
                        "additional_metrics": ["accuracy"],
                        "averaging": "binary",
                        "positive_label": "yes",
                    },
                },
            },
        ).json()["id"]
        split_res = client.post(f"/api/experiments/{exp_id}/split").json()
        test_row_idx = (
            split_res["manifest_summary"]["test_indices"][0]
            if "manifest_summary" in split_res
            else None
        )

        run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "XAI Train",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]
        assert _poll_training(client, run_id)["status"] == "completed"
        cand_id = client.get(f"/api/training/runs/{run_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        # 3. Create explainability run
        xai_res = client.post(
            "/api/explainability/runs",
            json={
                "artifact_id": art_id,
                "methods": [
                    "linear_coefficients",
                    "permutation_importance",
                    "partial_dependence",
                    "ice",
                ],
                "pdp_features": ["f1"],
                "pdp_grid_resolution": 5,
                "ice_feature": "f1",
                "ice_max_curves": 5,
            },
        )
        assert xai_res.status_code == 201
        xai_id = xai_res.json()["run_id"]
        assert client.get(f"/api/explainability/runs/{xai_id}").status_code == 200
        assert client.get(f"/api/explainability/runs/{xai_id}/importance").status_code == 200
        assert (
            client.get(f"/api/explainability/runs/{xai_id}/partial-dependence").status_code == 200
        )
        assert client.get(f"/api/explainability/runs/{xai_id}/ice").status_code == 200
        # SHAP was not requested -> 404 section
        assert client.get(f"/api/explainability/runs/{xai_id}/shap").status_code == 404

        # 4. Local explanation via manual feature values
        loc_res = client.post(
            "/api/explainability/local",
            json={"artifact_id": art_id, "feature_values": {"f1": 25.0, "f2": 50.0}},
        )
        assert loc_res.status_code == 200
        assert loc_res.json()["predicted_class"] == "yes"
        assert loc_res.json()["waterfall"]["steps"]

        if test_row_idx is not None:
            blocked = client.post(
                "/api/explainability/local",
                json={"artifact_id": art_id, "row_index": test_row_idx},
            )
            assert blocked.status_code == 422

        # 5. Missing artifact -> 404
        assert (
            client.post("/api/explainability/runs", json={"artifact_id": "missing-art"}).status_code
            == 404
        )
