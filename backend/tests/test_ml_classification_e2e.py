"""Steps 25-26: Full 26-step End-to-End Classification Training Workflow Verification (AML-060).

Verifies binary imbalanced classification, multiclass classification, non-blocking API
responsiveness during background training, candidate ranking, refit artifact persistence,
simulated application restart recovery, and original dataset SHA-256 invariance.
"""

import hashlib
from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def _make_settings(tmp_path: Path, db_name: str) -> Settings:
    db_url = f"sqlite:///{tmp_path / db_name}"
    upgrade_to_head(database_url=db_url)
    return Settings(storage_dir=tmp_path / "storage", database_url=db_url)


def _poll_until_terminal(client: TestClient, run_id: str, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/training/runs/{run_id}/status")
        assert res.status_code == 200
        last = res.json()
        if last["status"] in TERMINAL_RUN_STATUSES:
            return last
        time.sleep(0.15)
    raise AssertionError(f"Training run {run_id} did not finish within {timeout_s}s; last={last}")


def test_e2e_binary_imbalanced_classification_with_restart_and_artifact(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "e2e_cls_bin.db")

    rows = ["age,spend,region,churn"]
    regions = ["north", "south", "east", "west"]
    for i in range(90):
        # Imbalanced binary target (~22% positive)
        churn = "yes" if i % 4 == 0 and (i % 8 == 0 or i > 30) else "no"
        spend = 80.0 + (40.0 if churn == "yes" else 0.0) + (i % 10) * 1.5
        rows.append(f"{22 + (i % 40)},{spend:.2f},{regions[i % 4]},{churn}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    orig_sha = hashlib.sha256(csv_bytes).hexdigest()

    # Phase 1: Full workflow from upload through training & refit
    app1 = create_app(settings)
    with TestClient(app1) as client:
        ds = client.post(
            "/api/datasets/upload",
            files={"file": ("churn_e2e_m6.csv", csv_bytes, "text/csv")},
        ).json()
        ds_id = ds["id"]
        assert ds["sha256_checksum"] == orig_sha

        assert client.get(f"/api/datasets/{ds_id}/eda/overview").status_code == 200

        prep = client.post(
            f"/api/datasets/{ds_id}/preprocessing/configurations",
            json={
                "config": {
                    "name": "Churn M6 Prep",
                    "target_column": "churn",
                    "steps": [
                        {
                            "id": "ohe",
                            "category": "encoding",
                            "operation": "one_hot_encode",
                            "columns": ["region"],
                            "params": {"handle_unknown": "ignore"},
                        },
                        {
                            "id": "scl",
                            "category": "scaling",
                            "operation": "standard_scale",
                            "columns": ["age", "spend"],
                            "params": {},
                        },
                    ],
                }
            },
        ).json()

        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Churn M6 Classifier",
                    "target_column": "churn",
                    "problem_type": "binary_classification",
                    "selected_features": ["age", "spend", "region"],
                    "preprocessing_config_id": prep["id"],
                    "split": {
                        "mode": "train_test",
                        "strategy": "stratified",
                        "train_size": 0.8,
                        "validation_size": 0.0,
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
                        "additional_metrics": ["roc_auc", "accuracy"],
                        "averaging": "binary",
                        "positive_label": "yes",
                    },
                    "imbalance": {"strategy": "class_weight"},
                },
            },
        ).json()
        exp_id = exp["id"]

        assert client.post(f"/api/experiments/{exp_id}/split").status_code == 201
        assert (
            client.post(f"/api/experiments/{exp_id}/validate").json()["ready_for_training"] is True
        )
        assert client.get("/api/ml/classification/models").status_code == 200

        sub = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "E2E Binary Multi-Model Run",
                    "profile": "custom",
                    "include_baseline": True,
                    "candidates": [
                        {"model_id": "logistic_regression"},
                        {
                            "model_id": "random_forest_classifier",
                            "hyperparameters": {"n_estimators": 30},
                        },
                        {
                            "model_id": "hist_gradient_boosting_classifier",
                            "hyperparameters": {"max_iter": 30},
                        },
                    ],
                },
            },
        )
        assert sub.status_code == 201
        run_id = sub.json()["id"]

        # Verify backend remains responsive during active background training.
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/datasets").status_code == 200

        final_st = _poll_until_terminal(client, run_id)
        assert final_st["status"] == "completed"
        assert final_st["completed_candidates"] == 4

        results = client.get(f"/api/training/runs/{run_id}/results").json()
        assert results["evaluation_source"] == "cross_validation"
        assert results["comparison"]["eligible_count"] == 4
        top_cand = next(c for c in results["candidates"] if c["rank"] == 1 and not c["is_baseline"])

        refit = client.post(
            f"/api/training/runs/{run_id}/refit",
            json={"candidate_id": top_cand["id"], "include_validation_in_refit": False},
        )
        assert refit.status_code == 201
        art_id = refit.json()["id"]
        art_sha = refit.json()["sha256_checksum"]

    # Phase 2: Simulated Backend Restart — verify persisted run, results, artifact, & original CSV
    app2 = create_app(settings)
    with TestClient(app2) as client:
        reloaded = client.get(f"/api/training/runs/{run_id}").json()
        assert reloaded["status"] == "completed"
        assert reloaded["selected_candidate_id"] == top_cand["id"]
        assert len(reloaded["artifacts"]) == 1
        assert reloaded["artifacts"][0]["id"] == art_id
        assert reloaded["artifacts"][0]["sha256_checksum"] == art_sha

        reloaded_results = client.get(f"/api/training/runs/{run_id}/results").json()
        assert len(reloaded_results["candidates"]) == 4

        dl = client.get(f"/api/datasets/{ds_id}/download")
        assert dl.status_code == 200
        assert hashlib.sha256(dl.content).hexdigest() == orig_sha


def test_e2e_multiclass_fast_profile_workflow(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "e2e_cls_multi.db")

    rows = ["f1,f2,tier,segment"]
    segments = ["bronze", "silver", "gold"]
    for i in range(90):
        seg = segments[i % 3]
        f1 = (i % 3) * 10.0 + (i % 7) * 0.4
        f2 = 5.0 - (i % 3) * 3.0 + (i % 5) * 0.3
        rows.append(f"{f1:.2f},{f2:.2f},tier_{i % 6},{seg}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    app = create_app(settings)
    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/upload",
            files={"file": ("multi_e2e.csv", csv_bytes, "text/csv")},
        ).json()

        exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds["id"],
                "config": {
                    "name": "Multiclass M6 Exp",
                    "target_column": "segment",
                    "problem_type": "multiclass_classification",
                    "selected_features": ["f1", "f2", "tier"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {
                        "primary_metric": "f1",
                        "additional_metrics": ["accuracy", "balanced_accuracy"],
                        "averaging": "macro",
                    },
                },
            },
        ).json()

        sub = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp["id"],
                "config": {
                    "name": "Multiclass Fast Profile Run",
                    "profile": "fast",
                    "include_baseline": True,
                },
            },
        )
        assert sub.status_code == 201
        run_id = sub.json()["id"]

        final_st = _poll_until_terminal(client, run_id)
        assert final_st["status"] == "completed"
        results = client.get(f"/api/training/runs/{run_id}/results").json()
        assert results["comparison"]["top_model_beats_baseline"] is True
        assert results["comparison"]["eligible_count"] >= 3
