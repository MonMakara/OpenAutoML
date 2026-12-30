"""Steps 26-27: Full 25-step end-to-end ML experiment workflow verification (AML-050).

Covers both Classification and Regression lifecycles across Milestones 2, 3, 4, and 5,
including simulated backend restart persistence, snapshot immutability, and SHA-256 invariance.
"""

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


def _make_settings(tmp_path: Path, db_name: str) -> Settings:
    db_url = f"sqlite:///{tmp_path / db_name}"
    upgrade_to_head(database_url=db_url)
    return Settings(storage_dir=tmp_path / "storage", database_url=db_url)


def test_e2e_classification_experiment_lifecycle_with_restart(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "e2e_cls.db")

    rows = ["customer_id,age,tenure_months,monthly_spend,plan,churn"]
    plans = ["basic", "standard", "pro"]
    for i in range(60):
        churn = "yes" if i % 3 == 0 else "no"
        rows.append(
            f"C{i:04d},{22 + (i % 45)},{1 + (i % 36)},{30 + i * 1.5:.1f},{plans[i % 3]},{churn}"
        )
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    original_sha = hashlib.sha256(csv_bytes).hexdigest()

    # Phase 1: Upload -> Preview -> EDA -> Preprocessing -> Experiment -> Split -> Validate -> Snapshot
    app1 = create_app(settings)
    with TestClient(app1) as client:
        # 1. Upload dataset
        up = client.post(
            "/api/datasets/upload",
            files={"file": ("churn_e2e.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]
        assert up.json()["sha256_checksum"] == original_sha

        # 2-4. Preview, basic analysis, and EDA target exploration
        assert client.get(f"/api/datasets/{ds_id}/preview?page=1&page_size=10").status_code == 200
        assert client.get(f"/api/datasets/{ds_id}/analysis").status_code == 200
        assert (
            client.post(
                f"/api/datasets/{ds_id}/eda/target",
                json={"target_column": "churn"},
            ).status_code
            == 200
        )

        # 5. Create preprocessing configuration
        prep_res = client.post(
            f"/api/datasets/{ds_id}/preprocessing/configurations",
            json={
                "config": {
                    "name": "Churn Standard Prep",
                    "target_column": "churn",
                    "steps": [
                        {
                            "id": "enc_plan",
                            "category": "encoding",
                            "operation": "one_hot_encode",
                            "columns": ["plan"],
                            "params": {"handle_unknown": "ignore"},
                        },
                        {
                            "id": "scale_num",
                            "category": "scaling",
                            "operation": "standard_scale",
                            "columns": ["age", "tenure_months", "monthly_spend"],
                            "params": {},
                        },
                    ],
                }
            },
        )
        assert prep_res.status_code == 201
        prep_id = prep_res.json()["id"]

        # 6. Problem type recommendation
        rec_res = client.post(
            f"/api/datasets/{ds_id}/ml/problem-recommendation",
            json={"target_column": "churn"},
        )
        assert rec_res.status_code == 200
        assert rec_res.json()["recommended_problem_type"] == "binary_classification"

        # 7. Create experiment with full configuration
        exp_res = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Churn E2E Classifier",
                    "description": "End-to-end classification readiness check.",
                    "target_column": "churn",
                    "problem_type": "binary_classification",
                    "missing_target_policy": "error",
                    "selected_features": ["age", "tenure_months", "monthly_spend", "plan"],
                    "excluded_features": ["customer_id"],
                    "preprocessing_config_id": prep_id,
                    "split": {
                        "mode": "train_validation_test",
                        "strategy": "stratified",
                        "train_size": 0.6,
                        "validation_size": 0.2,
                        "test_size": 0.2,
                        "shuffle": True,
                        "random_state": 42,
                    },
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 4,
                        "shuffle": True,
                        "random_state": 42,
                    },
                    "metrics": {
                        "primary_metric": "f1",
                        "additional_metrics": ["roc_auc", "precision", "recall"],
                        "averaging": "binary",
                        "positive_label": "yes",
                    },
                    "imbalance": {"strategy": "class_weight"},
                    "resources": {
                        "profile": "balanced",
                        "max_training_duration_seconds": 300,
                        "max_cpu_workers": 2,
                        "memory_budget_mb": 2048,
                        "max_candidate_models": 5,
                        "deterministic_mode": True,
                    },
                    "random_state": 42,
                },
            },
        )
        assert exp_res.status_code == 201
        exp_id = exp_res.json()["id"]

        # 8. Generate reproducible 3-way stratified split manifest
        split_res = client.post(f"/api/experiments/{exp_id}/split")
        assert split_res.status_code == 201
        split_data = split_res.json()
        assert split_data["train_count"] == 36
        assert split_data["validation_count"] == 12
        assert split_data["test_count"] == 12
        assert split_data["excluded_count"] == 0
        split_id = split_data["split_id"]

        # 9. Validate training readiness
        val_res = client.post(f"/api/experiments/{exp_id}/validate")
        assert val_res.status_code == 200
        assert val_res.json()["ready_for_training"] is True
        assert val_res.json()["status"] == "ready_for_training"

        # 10. Create immutable snapshot
        snap_res = client.post(f"/api/experiments/{exp_id}/snapshot")
        assert snap_res.status_code == 201
        snap_sha = snap_res.json()["snapshot_sha256"]
        assert snap_res.json()["split_id"] == split_id

        # 11. Duplicate experiment
        dup_res = client.post(
            f"/api/experiments/{exp_id}/duplicate",
            json={"name": "Churn E2E Classifier Copy"},
        )
        assert dup_res.status_code == 201
        dup_id = dup_res.json()["id"]
        assert dup_res.json()["status"] == "draft"

    # Phase 2: Simulated Backend Restart — verify full SQLite + Storage persistence
    app2 = create_app(settings)
    with TestClient(app2) as client:
        reloaded_exp = client.get(f"/api/experiments/{exp_id}")
        assert reloaded_exp.status_code == 200
        assert reloaded_exp.json()["status"] == "ready_for_training"
        assert reloaded_exp.json()["latest_split_id"] == split_id
        assert reloaded_exp.json()["checksum_matches_dataset"] is True

        reloaded_split = client.get(f"/api/experiments/{exp_id}/split")
        assert reloaded_split.status_code == 200
        assert reloaded_split.json()["split_id"] == split_id
        assert reloaded_split.json()["train_count"] == 36

        reloaded_snaps = client.get(f"/api/experiments/{exp_id}/snapshots")
        assert reloaded_snaps.status_code == 200
        assert len(reloaded_snaps.json()) == 1
        assert reloaded_snaps.json()[0]["snapshot_sha256"] == snap_sha

        # Original uploaded dataset remains completely untouched
        dl = client.get(f"/api/datasets/{ds_id}/download")
        assert dl.status_code == 200
        assert hashlib.sha256(dl.content).hexdigest() == original_sha

        # Delete experiments and confirm dataset & preprocessing remain intact
        assert client.delete(f"/api/experiments/{dup_id}").status_code == 200
        assert client.delete(f"/api/experiments/{exp_id}").status_code == 200
        assert client.get(f"/api/datasets/{ds_id}").status_code == 200
        assert client.get(f"/api/preprocessing/configurations/{prep_id}").status_code == 200


def test_e2e_regression_chronological_workflow_with_restart(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "e2e_reg.db")

    rows = ["sale_date,sqft,bedrooms,neighborhood,sale_price"]
    hoods = ["north", "south", "east"]
    for i in range(50):
        day = f"2025-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
        price = "" if i == 5 else f"{180000 + i * 2500.5:.1f}"
        rows.append(f"{day},{1100 + i * 25},{2 + (i % 4)},{hoods[i % 3]},{price}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    original_sha = hashlib.sha256(csv_bytes).hexdigest()

    app1 = create_app(settings)
    with TestClient(app1) as client:
        ds_id = client.post(
            "/api/datasets/upload",
            files={"file": ("housing_e2e.csv", csv_bytes, "text/csv")},
        ).json()["id"]

        rec = client.post(
            f"/api/datasets/{ds_id}/ml/problem-recommendation",
            json={"target_column": "sale_price"},
        ).json()
        assert rec["recommended_problem_type"] == "regression"

        exp_res = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "config": {
                    "name": "Housing Chronological Regressor",
                    "target_column": "sale_price",
                    "problem_type": "regression",
                    "missing_target_policy": "drop_rows",
                    "selected_features": ["sqft", "bedrooms", "neighborhood"],
                    "split": {
                        "mode": "train_test",
                        "strategy": "chronological",
                        "train_size": 0.8,
                        "validation_size": 0.0,
                        "test_size": 0.2,
                        "shuffle": False,
                        "random_state": 42,
                        "time_column": "sale_date",
                        "temporal_gap": 1,
                        "include_split_columns_as_features": False,
                    },
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "time_series_split",
                        "n_splits": 4,
                        "shuffle": False,
                        "random_state": None,
                        "gap": 1,
                    },
                    "metrics": {
                        "primary_metric": "rmse",
                        "additional_metrics": ["mae", "r2"],
                        "averaging": None,
                        "positive_label": None,
                    },
                    "imbalance": {"strategy": "none"},
                    "resources": {
                        "profile": "fast",
                        "max_training_duration_seconds": 120,
                        "max_cpu_workers": 2,
                        "memory_budget_mb": 1024,
                        "max_candidate_models": 3,
                        "deterministic_mode": True,
                    },
                },
            },
        )
        assert exp_res.status_code == 201
        exp_id = exp_res.json()["id"]

        split_res = client.post(f"/api/experiments/{exp_id}/split")
        assert split_res.status_code == 201
        split_data = split_res.json()
        # 1 missing target row + 1 temporal gap row excluded -> 48 assigned rows.
        assert split_data["excluded_count"] == 2
        assert split_data["train_count"] + split_data["test_count"] == 48
        assert (
            split_data["quality"]["chronological_diagnostics"]["chronological_order_verified"]
            is True
        )

        val_res = client.post(f"/api/experiments/{exp_id}/validate")
        assert val_res.status_code == 200
        assert val_res.json()["ready_for_training"] is True

        snap_res = client.post(f"/api/experiments/{exp_id}/snapshot")
        assert snap_res.status_code == 201
        snap_sha = snap_res.json()["snapshot_sha256"]

    # Simulated Restart Verification
    app2 = create_app(settings)
    with TestClient(app2) as client:
        assert client.get(f"/api/experiments/{exp_id}").json()["status"] == "ready_for_training"
        assert client.get(f"/api/experiments/{exp_id}/split").json()["excluded_count"] == 2
        assert (
            client.get(f"/api/experiments/{exp_id}/snapshots").json()[0]["snapshot_sha256"]
            == snap_sha
        )
        dl = client.get(f"/api/datasets/{ds_id}/download")
        assert hashlib.sha256(dl.content).hexdigest() == original_sha
