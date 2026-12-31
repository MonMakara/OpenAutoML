"""Step 22: Integration tests linking Explainability with Milestone 9 evaluations."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.api.explainability import router as explainability_router
from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES

TERMINAL_EVAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})


def _poll_until(client: TestClient, url: str, terminal_set: set[str] | frozenset[str]) -> dict:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        res = client.get(url).json()
        if res["status"] in terminal_set:
            return res
        time.sleep(0.15)
    raise AssertionError(f"Timed out polling {url}")


def test_explainability_links_milestone9_evaluation_with_calibration_and_threshold_disclosures(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'm10_m9_link.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=tmp_path / "storage", database_url=db_url))
    app.include_router(explainability_router)

    rows = ["f1,f2,target"] + [
        f"{float(i)},{float(i * 2)},{'yes' if i >= 20 else 'no'}" for i in range(40)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    with TestClient(app) as client:
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("link.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "M9+M10 Link Exp",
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
        client.post(f"/api/experiments/{exp_id}/split")
        run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "Train LR",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]
        assert (
            _poll_until(client, f"/api/training/runs/{run_id}/status", TERMINAL_RUN_STATUSES)[
                "status"
            ]
            == "completed"
        )
        cand_id = client.get(f"/api/training/runs/{run_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        # Submit Milestone 9 validation_partition evaluation with custom threshold + calibration
        ev_res = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "validation_partition",
                "decision_threshold": 0.35,
                "calibration_method": "sigmoid",
            },
        )
        assert ev_res.status_code in (200, 201)
        ev_id = ev_res.json()["id"]
        assert (
            _poll_until(client, f"/api/evaluations/{ev_id}/status", TERMINAL_EVAL_STATUSES)[
                "status"
            ]
            == "completed"
        )

        # Explain using evaluation_id only (artifact_id resolved automatically)
        xai_res = client.post(
            "/api/explainability/runs",
            json={
                "evaluation_id": ev_id,
                "methods": ["linear_coefficients", "permutation_importance"],
            },
        )
        assert xai_res.status_code == 201
        body = xai_res.json()
        assert body["artifact_id"] == art_id
        assert body["evaluation_id"] == ev_id
        assert body["evaluation_context"]["calibration_active"] is True
        assert body["evaluation_context"]["custom_threshold_active"] is True
        assert any("calibration" in w.lower() for w in body["warnings"])
        assert any("threshold" in w.lower() for w in body["warnings"])

        # Local explanation via evaluation_id also preserves disclosures
        loc_res = client.post(
            "/api/explainability/local",
            json={"evaluation_id": ev_id, "feature_values": {"f1": 30.0, "f2": 60.0}},
        )
        assert loc_res.status_code == 200
        assert loc_res.json()["evaluation_id"] == ev_id
        assert loc_res.json()["evaluation_context"]["custom_threshold_active"] is True
