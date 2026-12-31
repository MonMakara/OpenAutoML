"""Step 29: Full Classification and Regression End-to-End XAI workflow tests."""

import hashlib
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES

TERMINAL_EVAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})


def _poll(client: TestClient, url: str, terminal: frozenset[str] | set[str]) -> dict:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        res = client.get(url).json()
        if res["status"] in terminal:
            return res
        time.sleep(0.15)
    raise AssertionError(f"Timed out polling {url}")


def test_e2e_multiclass_classification_preprocessing_eval_xai_and_restart(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'e2e_cls_xai.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)

    rows = ["f1,cat,target"]
    cats = ["north", "south", "east"]
    labels = ["low", "mid", "high"]
    for i in range(45):
        rows.append(f"{float(i)},{cats[i % 3]},{labels[i // 15]}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    orig_sha = hashlib.sha256(csv_bytes).hexdigest()

    app1 = create_app(settings)
    with TestClient(app1) as client:
        ds = client.post(
            "/api/datasets/upload", files={"file": ("multi.csv", csv_bytes, "text/csv")}
        ).json()
        ds_id = ds["id"]
        assert ds["sha256_checksum"] == orig_sha

        prep_id = client.post(
            f"/api/datasets/{ds_id}/preprocessing/configurations",
            json={
                "config": {
                    "name": "Multi Prep",
                    "target_column": "target",
                    "steps": [
                        {
                            "id": "ohe",
                            "category": "encoding",
                            "operation": "one_hot_encode",
                            "columns": ["cat"],
                            "params": {"handle_unknown": "ignore"},
                        }
                    ],
                }
            },
        ).json()["id"]

        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Multi Cls XAI",
                    "target_column": "target",
                    "problem_type": "multiclass_classification",
                    "selected_features": ["f1", "cat"],
                    "preprocessing_config_id": prep_id,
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
                        "averaging": "macro",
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
                    "name": "Train RF",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [
                        {
                            "model_id": "random_forest_classifier",
                            "hyperparameters": {"n_estimators": 15},
                        }
                    ],
                },
            },
        ).json()["id"]
        assert (
            _poll(client, f"/api/training/runs/{run_id}/status", TERMINAL_RUN_STATUSES)["status"]
            == "completed"
        )
        cand_id = client.get(f"/api/training/runs/{run_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        ev_id = client.post(
            "/api/evaluations",
            json={
                "artifact_id": art_id,
                "artifact_source": "training",
                "evaluation_source": "validation_partition",
            },
        ).json()["id"]
        assert (
            _poll(client, f"/api/evaluations/{ev_id}/status", TERMINAL_EVAL_STATUSES)["status"]
            == "completed"
        )

        xai_res = client.post(
            "/api/explainability/runs",
            json={
                "evaluation_id": ev_id,
                "methods": [
                    "native_importance",
                    "permutation_importance",
                    "partial_dependence",
                    "ice",
                ],
                "target_class": "high",
                "pdp_features": ["f1"],
                "pdp_grid_resolution": 5,
                "ice_feature": "f1",
                "ice_max_curves": 5,
            },
        )
        assert xai_res.status_code == 201
        xai_id = xai_res.json()["run_id"]

        loc = client.post(
            "/api/explainability/local",
            json={
                "evaluation_id": ev_id,
                "feature_values": {"f1": 40.0, "cat": "north"},
                "target_class": "high",
            },
        )
        assert loc.status_code == 200
        assert loc.json()["probabilities"] is not None

        comb_json = client.get(f"/api/explainability/runs/{xai_id}/combined-report?format=json")
        assert comb_json.status_code == 200
        assert json.loads(comb_json.text)["evaluation_evidence"]["evaluation_id"] == ev_id

        assert client.get(f"/api/datasets/{ds_id}").json()["sha256_checksum"] == orig_sha

    app2 = create_app(settings)
    with TestClient(app2) as client2:
        assert client2.get(f"/api/explainability/runs/{xai_id}").status_code == 200


def test_e2e_regression_target_transform_eval_and_xai(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'e2e_reg_xai.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)

    rows = ["x1,x2,y"] + [
        f"{float(i + 1)},{float((i % 5) + 1)},{float((i + 1) * 5.0)}" for i in range(36)
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        ds_id = client.post(
            "/api/datasets/upload", files={"file": ("reg.csv", csv_bytes, "text/csv")}
        ).json()["id"]
        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Reg XAI",
                    "target_column": "y",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "split": {
                        "mode": "train_validation_test",
                        "strategy": "random",
                        "train_size": 0.6,
                        "validation_size": 0.2,
                        "test_size": 0.2,
                        "random_state": 42,
                    },
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {"primary_metric": "rmse", "additional_metrics": ["r2"]},
                },
            },
        ).json()["id"]
        client.post(f"/api/experiments/{exp_id}/split")
        run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "Train Ridge",
                    "profile": "custom",
                    "include_baseline": False,
                    "target_transform": {"method": "log1p"},
                    "candidates": [{"model_id": "ridge_regressor"}],
                },
            },
        ).json()["id"]
        assert (
            _poll(client, f"/api/training/runs/{run_id}/status", TERMINAL_RUN_STATUSES)["status"]
            == "completed"
        )
        cand_id = client.get(f"/api/training/runs/{run_id}/results").json()["candidates"][0]["id"]
        art_id = client.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        xai_res = client.post(
            "/api/explainability/runs",
            json={
                "artifact_id": art_id,
                "methods": ["linear_coefficients", "permutation_importance", "partial_dependence"],
                "pdp_features": ["x1"],
                "pdp_grid_resolution": 5,
            },
        )
        assert xai_res.status_code == 201
        xai_id = xai_res.json()["run_id"]
        imp = client.get(f"/api/explainability/runs/{xai_id}/importance").json()
        assert imp["results"]["linear_coefficients"]["output_space"] == "transformed_target"
