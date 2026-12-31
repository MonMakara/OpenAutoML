"""Steps 33-34 End-to-End evaluation workflow verification tests (AML-090)."""

import hashlib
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


def _poll_status(client: TestClient, url: str, timeout: float = 35.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(url)
        assert resp.status_code == 200, resp.text
        st = resp.json()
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


def test_e2e_binary_classification_train_opt_compare_held_out_reuse_and_restart(
    tmp_path: Path,
) -> None:
    """E2E Workflow 1: Binary classification across train + optimization + held-out + restart."""
    db_url = f"sqlite:///{tmp_path / 'e2e_eval_cls.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    app1 = create_app(settings=settings)
    with TestClient(app1, raise_server_exceptions=False) as client:
        rng = np.random.default_rng(2026)
        n = 90
        x1 = rng.normal(0.0, 1.0, size=n)
        x2 = rng.normal(0.0, 1.0, size=n)
        y = (1.6 * x1 - 1.3 * x2 + rng.normal(0.0, 0.35, size=n) > 0).astype(int)
        csv_buf = io.BytesIO()
        pd.DataFrame({"x1": x1, "x2": x2, "churn": y}).to_csv(csv_buf, index=False)

        up = client.post(
            "/api/datasets/upload",
            files={"file": ("e2e_cls.csv", csv_buf.getvalue(), "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]
        orig_checksum = up.json()["sha256_checksum"]
        stored_ds_file = next((storage_dir / "datasets").rglob("*.csv"))
        orig_file_sha = hashlib.sha256(stored_ds_file.read_bytes()).hexdigest()

        exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "E2E Eval Cls",
                    "target_column": "churn",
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

        # Standard training run
        tr_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "E2E Cls Standard Train",
                    "profile": "custom",
                    "include_baseline": True,
                    "candidates": [{"model_id": "logistic_regression", "hyperparameters": {}}],
                },
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/training/runs/{tr_id}/status")["status"] == "completed"
        tr_res = client.get(f"/api/training/runs/{tr_id}/results").json()
        tr_cand_id = next(c["id"] for c in tr_res["candidates"] if not c["is_baseline"])
        tr_art_id = client.post(
            f"/api/training/runs/{tr_id}/refit",
            json={"candidate_id": tr_cand_id, "include_validation_in_refit": False},
        ).json()["id"]

        # Hyperparameter optimization run on the same experiment & split
        opt_id = client.post(
            "/api/optimization/runs",
            json={
                "experiment_id": exp_id,
                "config": {
                    "name": "E2E Cls Opt",
                    "profile": "custom",
                    "method": "random_search",
                    "model_ids": ["logistic_regression"],
                    "include_default_reference": True,
                    "include_baseline": False,
                    "max_trials": 3,
                    "max_trials_per_model": 3,
                    "random_state": 42,
                },
            },
        ).json()["id"]
        assert (
            _poll_status(client, f"/api/optimization/runs/{opt_id}/status")["status"] == "completed"
        )
        opt_res = client.get(f"/api/optimization/runs/{opt_id}/results").json()
        best_trial_id = opt_res["best_trial_id"]
        opt_art_id = client.post(
            f"/api/optimization/runs/{opt_id}/refit",
            json={"trial_id": best_trial_id, "include_validation_in_refit": False},
        ).json()["id"]

        # Cross-run compatible model comparison across training + optimization
        cmp_resp = client.post(
            "/api/evaluations/compare",
            json={
                "training_run_ids": [tr_id],
                "optimization_run_ids": [opt_id],
                "rank_by_metric": "f1",
            },
        )
        assert cmp_resp.status_code == 200, cmp_resp.text
        cmp_data = cmp_resp.json()
        assert cmp_data["group_count"] == 1
        group = cmp_data["comparison_groups"][0]
        assert len(group["ranked_candidates"]) >= 2
        assert len(group["baselines"]) >= 1

        # Prior held-out test usage before first evaluation
        u0 = client.get(
            f"/api/evaluations/test-usage?dataset_id={ds_id}&split_id={split_id}"
        ).json()
        assert u0["previously_evaluated"] is False
        assert u0["prior_evaluation_count"] == 0

        # Submit confirmed held-out evaluation on optimization artifact
        sub1 = client.post(
            "/api/evaluations",
            json={
                "artifact_id": opt_art_id,
                "artifact_source": "optimization",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
                "name": "Optimized Final Test",
            },
        )
        assert sub1.status_code == 201, sub1.text
        ev1_id = sub1.json()["id"]
        assert _poll_status(client, f"/api/evaluations/{ev1_id}/status")["status"] == "completed"

        ev1_detail = client.get(f"/api/evaluations/{ev1_id}").json()
        assert ev1_detail["is_immutable"] is True
        assert ev1_detail["evaluation_source"] == "held_out_test"
        assert ev1_detail["primary_metric_value"] is not None

        # Verify all classification sub-endpoints
        assert client.get(f"/api/evaluations/{ev1_id}/metrics").status_code == 200
        assert client.get(f"/api/evaluations/{ev1_id}/diagnostics").status_code == 200
        assert client.get(f"/api/evaluations/{ev1_id}/confusion-matrix").status_code == 200
        assert client.get(f"/api/evaluations/{ev1_id}/roc").json()["available"] is True
        assert client.get(f"/api/evaluations/{ev1_id}/precision-recall").json()["available"] is True
        assert client.get(f"/api/evaluations/{ev1_id}/calibration").json()["available"] is True
        thr = client.get(f"/api/evaluations/{ev1_id}/threshold-analysis").json()
        assert thr["available"] is True
        assert thr["selection_allowed"] is False
        assert client.get(f"/api/evaluations/{ev1_id}/errors").status_code == 200

        # All 4 report formats download cleanly and preserve held_out_test
        for fmt in ("json", "csv", "html", "markdown"):
            rep = client.get(f"/api/evaluations/{ev1_id}/report?format={fmt}")
            assert rep.status_code == 200
            assert "held_out_test" in rep.text

        # Idempotent re-submission returns 200 OK & reuses existing evaluation
        sub1_dup = client.post(
            "/api/evaluations",
            json={
                "artifact_id": opt_art_id,
                "artifact_source": "optimization",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
                "name": "Optimized Final Test",
            },
        )
        assert sub1_dup.status_code == 200
        assert sub1_dup.json()["id"] == ev1_id
        assert sub1_dup.json()["reused_existing"] is True

        # Second distinct model evaluated on the same held-out split triggers reuse warning
        sub2 = client.post(
            "/api/evaluations",
            json={
                "artifact_id": tr_art_id,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
                "name": "Training Final Test",
            },
        )
        assert sub2.status_code == 201
        ev2_id = sub2.json()["id"]
        assert _poll_status(client, f"/api/evaluations/{ev2_id}/status")["status"] == "completed"
        ev2_detail = client.get(f"/api/evaluations/{ev2_id}").json()
        assert ev2_detail["test_reuse_summary"]["previously_evaluated"] is True
        assert ev2_detail["test_reuse_summary"]["prior_evaluation_count"] == 1

        # Original dataset checksum untouched
        ds_now = client.get(f"/api/datasets/{ds_id}").json()
        assert ds_now["sha256_checksum"] == orig_checksum
        assert hashlib.sha256(stored_ds_file.read_bytes()).hexdigest() == orig_file_sha

    # Simulate server restart and confirm immutable evaluation history persists
    app2 = create_app(settings=settings)
    with TestClient(app2, raise_server_exceptions=False) as client2:
        hist = client2.get(f"/api/evaluations?dataset_id={ds_id}").json()
        assert hist["pagination"]["total"] == 2
        ids = {item["id"] for item in hist["items"]}
        assert ids == {ev1_id, ev2_id}
        assert all(item["is_immutable"] is True for item in hist["items"])


def test_e2e_regression_log1p_and_multiclass_with_incompatible_comparison_separation(
    tmp_path: Path,
) -> None:
    """E2E Workflows 2 & 3: Regression (log1p + residuals) & 3-class multiclass OvR + separation."""
    db_url = f"sqlite:///{tmp_path / 'e2e_eval_reg_mc.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))

    with TestClient(app, raise_server_exceptions=False) as client:
        rng = np.random.default_rng(303)
        n = 90
        x1 = rng.uniform(0.5, 4.0, size=n)
        x2 = rng.normal(0.0, 1.0, size=n)
        y_reg = np.exp(1.2 + 0.55 * x1 + 0.1 * x2) + rng.normal(0.0, 0.4, size=n)
        # 3 well-separated classes
        cls_idx = np.where(x1 < 1.6, "low", np.where(x1 < 2.8, "mid", "high"))
        buf = io.BytesIO()
        pd.DataFrame({"x1": x1, "x2": x2, "price": y_reg, "tier": cls_idx}).to_csv(buf, index=False)

        ds_id = client.post(
            "/api/datasets/upload",
            files={"file": ("e2e_reg_mc.csv", buf.getvalue(), "text/csv")},
        ).json()["id"]

        # --- Workflow 2: Regression with log1p target transform ---
        exp_reg = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "E2E Reg Log1p",
                    "target_column": "price",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "split": {"strategy": "random", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {"enabled": True, "strategy": "kfold", "n_splits": 3},
                    "metrics": {"primary_metric": "rmse"},
                },
            },
        ).json()["id"]
        client.post(f"/api/experiments/{exp_reg}/split")

        tr_reg_resp = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_reg,
                "config": {
                    "name": "E2E Reg Train",
                    "profile": "custom",
                    "include_baseline": True,
                    "target_transform": {"method": "log1p"},
                    "candidates": [{"model_id": "ridge_regressor", "hyperparameters": {}}],
                },
            },
        )
        assert tr_reg_resp.status_code == 201, tr_reg_resp.text
        tr_reg = tr_reg_resp.json()["id"]
        assert _poll_status(client, f"/api/training/runs/{tr_reg}/status")["status"] == "completed"
        reg_cands = client.get(f"/api/training/runs/{tr_reg}/results").json()["candidates"]
        reg_cid = next(c["id"] for c in reg_cands if not c["is_baseline"])
        reg_art = client.post(
            f"/api/training/runs/{tr_reg}/refit",
            json={"candidate_id": reg_cid, "include_validation_in_refit": False},
        ).json()["id"]

        ev_reg = client.post(
            "/api/evaluations",
            json={
                "artifact_id": reg_art,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/evaluations/{ev_reg}/status")["status"] == "completed"

        reg_m = client.get(f"/api/evaluations/{ev_reg}/metrics").json()
        assert reg_m["metrics"]["r2"]["value"] > 0.85
        assert reg_m["metrics"]["rmse"]["value"] is not None

        res_ep = client.get(f"/api/evaluations/{ev_reg}/residuals")
        assert res_ep.status_code == 200
        res_data = res_ep.json()
        assert res_data["residuals"]["residual_summary"]["count"] == 18
        assert res_data["advanced_residuals"]["qq_plot"]["available"] is True
        assert len(res_data["advanced_residuals"]["largest_errors"]) >= 1

        rep_json = client.get(f"/api/evaluations/{ev_reg}/report?format=json")
        assert rep_json.status_code == 200
        assert json.loads(rep_json.text)["3_problem_type"] == "regression"
        assert client.get(f"/api/evaluations/{ev_reg}/roc").status_code == 422

        # --- Workflow 3: 3-class Multiclass Classification ---
        exp_mc = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "E2E Multiclass",
                    "target_column": "tier",
                    "problem_type": "multiclass_classification",
                    "selected_features": ["x1", "x2"],
                    "split": {"strategy": "stratified", "test_size": 0.2, "random_state": 42},
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                    },
                    "metrics": {"primary_metric": "f1", "averaging": "macro"},
                },
            },
        ).json()["id"]
        client.post(f"/api/experiments/{exp_mc}/split")

        tr_mc = client.post(
            "/api/training/runs",
            json={
                "experiment_id": exp_mc,
                "config": {
                    "name": "E2E Multiclass Train",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression", "hyperparameters": {}}],
                },
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/training/runs/{tr_mc}/status")["status"] == "completed"
        mc_cid = client.get(f"/api/training/runs/{tr_mc}/results").json()["candidates"][0]["id"]
        mc_art = client.post(
            f"/api/training/runs/{tr_mc}/refit",
            json={"candidate_id": mc_cid, "include_validation_in_refit": False},
        ).json()["id"]

        ev_mc = client.post(
            "/api/evaluations",
            json={
                "artifact_id": mc_art,
                "artifact_source": "training",
                "evaluation_source": "held_out_test",
                "confirmed_final_evaluation": True,
            },
        ).json()["id"]
        assert _poll_status(client, f"/api/evaluations/{ev_mc}/status")["status"] == "completed"

        cm_mc = client.get(f"/api/evaluations/{ev_mc}/confusion-matrix").json()
        assert cm_mc["total_classes"] == 3
        roc_mc = client.get(f"/api/evaluations/{ev_mc}/roc").json()
        assert roc_mc["mode"] == "multiclass_ovr"
        assert len(roc_mc["curves"]) == 3
        pr_mc = client.get(f"/api/evaluations/{ev_mc}/precision-recall").json()
        assert pr_mc["mode"] == "multiclass_ovr"
        assert len(pr_mc["curves"]) == 3
        cal_mc = client.get(f"/api/evaluations/{ev_mc}/calibration").json()
        assert cal_mc["available"] is True

        # Cross-task incompatible comparison separates into 2 distinct groups (never mixed!)
        cmp_incompat = client.post(
            "/api/evaluations/compare",
            json={"training_run_ids": [tr_reg, tr_mc]},
        )
        assert cmp_incompat.status_code == 200
        assert cmp_incompat.json()["group_count"] == 2
        assert cmp_incompat.json()["compatible_single_group"] is False
