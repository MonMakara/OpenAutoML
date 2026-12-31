"""End-to-end Milestone 12 verification: classification, regression, versions, registry, repro & restart."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def _wait_for_run(client: TestClient, run_id: str, timeout_s: float = 25.0) -> str:
    deadline = time.monotonic() + timeout_s
    last_status = "pending"
    while time.monotonic() < deadline:
        last_status = client.get(f"/api/training/runs/{run_id}/status").json()["status"]
        if last_status in TERMINAL_RUN_STATUSES:
            return last_status
        time.sleep(0.15)
    return last_status


def test_full_m12_lifecycle_classification_regression_repro_and_restart_persistence(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'e2e_m12.db'}"
    storage_dir = tmp_path / "storage"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=storage_dir, database_url=db_url)

    clf_rows = ["f1,f2,target"] + [
        f"{i * 0.25:.2f},{(i % 7) * 0.3:.2f},{1 if i >= 30 else 0}" for i in range(60)
    ]
    clf_csv = ("\n".join(clf_rows) + "\n").encode("utf-8")
    clf_v2_rows = clf_rows + ["15.50,1.20,1", "16.00,0.90,1"]
    clf_v2_csv = ("\n".join(clf_v2_rows) + "\n").encode("utf-8")

    reg_rows = ["x1,x2,y"] + [
        f"{i * 0.5:.2f},{(i % 5) * 1.1:.2f},{2.0 * (i * 0.5) + 0.5 * (i % 5) + 1.0:.3f}"
        for i in range(50)
    ]
    reg_csv = ("\n".join(reg_rows) + "\n").encode("utf-8")

    # =========================================================================
    # Session 1: Full Classification + Regression + Versions + Registry + Repro
    # =========================================================================
    with TestClient(create_app(settings)) as client:
        # 1. Classification upload -> experiment -> split -> snapshot -> train -> refit
        clf_ds = client.post(
            "/api/datasets/upload", files={"file": ("clf_e2e.csv", clf_csv, "text/csv")}
        ).json()
        clf_ds_id = clf_ds["id"]

        clf_exp = client.post(
            "/api/experiments",
            json={
                "dataset_id": clf_ds_id,
                "config": {
                    "name": "E2E Clf Exp",
                    "target_column": "target",
                    "problem_type": "binary_classification",
                    "selected_features": ["f1", "f2"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {"primary_metric": "accuracy"},
                },
            },
        ).json()
        clf_exp_id = clf_exp["id"]
        assert client.post(f"/api/experiments/{clf_exp_id}/split").status_code in (200, 201)
        assert client.post(f"/api/experiments/{clf_exp_id}/snapshot").status_code in (200, 201)

        clf_run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": clf_exp_id,
                "config": {
                    "name": "E2E Clf Run",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "logistic_regression"}],
                },
            },
        ).json()["id"]
        assert _wait_for_run(client, clf_run_id) == "completed"

        cands = client.get(f"/api/training/runs/{clf_run_id}/candidates").json()
        cand_id = cands[0]["id"]
        refit_res = client.post(
            f"/api/training/runs/{clf_run_id}/refit",
            json={"candidate_id": cand_id},
        )
        assert refit_res.status_code == 201, refit_res.text
        clf_art_id = refit_res.json()["id"]

        # Register classification model in Model Registry
        rm_clf = client.post(
            "/api/models/registry",
            json={
                "name": "E2E Churn Model",
                "problem_type": "binary_classification",
                "target_column": "target",
                "initial_artifact_id": clf_art_id,
                "initial_artifact_source": "training",
            },
        )
        assert rm_clf.status_code == 201, rm_clf.text
        clf_rm_id = rm_clf.json()["id"]
        clf_mv_id = rm_clf.json()["latest_version"]["id"]

        assert client.get(f"/api/models/versions/{clf_mv_id}/integrity").json()["verified"] is True
        card = client.get(f"/api/models/versions/{clf_mv_id}/card").json()
        assert card["auto_generated_facts"]["artifact_checksum"]
        lin = client.get(f"/api/models/versions/{clf_mv_id}/lineage").json()
        assert len(lin["nodes"]) >= 4

        # Dataset v2 upload & comparison (v1 preserved)
        v1 = client.get(f"/api/datasets/{clf_ds_id}/versions").json()["versions"][0]
        v2_res = client.post(
            f"/api/datasets/{clf_ds_id}/versions",
            files={"file": ("clf_e2e_v2.csv", clf_v2_csv, "text/csv")},
            data={"description": "Added 2 rows", "activate": "false"},
        )
        assert v2_res.status_code == 201
        v2 = v2_res.json()
        cmp_dv = client.get(
            f"/api/datasets/{clf_ds_id}/versions/compare",
            params={"base_version_id": v1["id"], "target_version_id": v2["id"]},
        ).json()
        assert cmp_dv["compatibility"] == "compatible_schema"
        assert cmp_dv["deltas"]["row_count_delta"] == 2

        # Export & review-gated import
        exported = client.get(
            f"/api/experiments/{clf_exp_id}/export", params={"format": "json_config"}
        )
        assert exported.status_code == 200
        imp = client.post(
            "/api/experiments/import",
            json={
                "payload_json": exported.text,
                "target_dataset_id": clf_ds_id,
                "confirmed_review": True,
                "name_override": "E2E Imported Draft",
            },
        )
        assert imp.status_code == 200
        assert imp.json()["name"] == "E2E Imported Draft"

        # Controlled Reproduction via API + M11 background worker + verification
        pre = client.post(
            "/api/reproductions/preflight",
            json={
                "reference_run_type": "training",
                "reference_run_id": clf_run_id,
                "mode": "reproduce_configuration",
            },
        ).json()
        assert pre["ready"] is True

        repro = client.post(
            "/api/reproductions",
            json={
                "reference_run_type": "training",
                "reference_run_id": clf_run_id,
                "mode": "reproduce_configuration",
            },
        )
        assert repro.status_code == 201, repro.text
        repro_id = repro.json()["id"]
        repro_run_id = repro.json()["reproduced_run_id"]
        assert repro_run_id != clf_run_id
        assert _wait_for_run(client, repro_run_id) == "completed"

        verified = client.post(f"/api/reproductions/{repro_id}/verify").json()
        assert verified["verification_status"] == "numerically_consistent"

        # 2. Regression E2E: upload -> experiment -> split -> train -> refit -> register
        reg_ds_id = client.post(
            "/api/datasets/upload", files={"file": ("reg_e2e.csv", reg_csv, "text/csv")}
        ).json()["id"]
        reg_exp_id = client.post(
            "/api/experiments",
            json={
                "dataset_id": reg_ds_id,
                "config": {
                    "name": "E2E Reg Exp",
                    "target_column": "y",
                    "problem_type": "regression",
                    "selected_features": ["x1", "x2"],
                    "cross_validation": {
                        "enabled": True,
                        "strategy": "kfold",
                        "n_splits": 3,
                        "random_state": 42,
                    },
                    "metrics": {"primary_metric": "r2"},
                },
            },
        ).json()["id"]
        assert client.post(f"/api/experiments/{reg_exp_id}/split").status_code in (200, 201)
        reg_run_id = client.post(
            "/api/training/runs",
            json={
                "experiment_id": reg_exp_id,
                "config": {
                    "name": "E2E Reg Run",
                    "profile": "custom",
                    "include_baseline": False,
                    "candidates": [{"model_id": "linear_regression"}],
                },
            },
        ).json()["id"]
        assert _wait_for_run(client, reg_run_id) == "completed"
        reg_cand_id = client.get(f"/api/training/runs/{reg_run_id}/candidates").json()[0]["id"]
        reg_art_id = client.post(
            f"/api/training/runs/{reg_run_id}/refit",
            json={"candidate_id": reg_cand_id},
        ).json()["id"]
        rm_reg = client.post(
            "/api/models/registry",
            json={
                "name": "E2E Price Regressor",
                "problem_type": "regression",
                "target_column": "y",
                "initial_artifact_id": reg_art_id,
                "initial_artifact_source": "training",
            },
        )
        assert rm_reg.status_code == 201
        reg_mv_id = rm_reg.json()["latest_version"]["id"]

        # Archive regression experiment to verify archived persistence across restart
        assert client.post(f"/api/experiments/{reg_exp_id}/archive").status_code == 200

    # =========================================================================
    # Session 2: Application Restart Verification & Edge Cases
    # =========================================================================
    with TestClient(create_app(settings)) as restarted:
        # Dataset versions, registered models, reproductions & SHA-256 integrity persist cleanly
        dvs = restarted.get(f"/api/datasets/{clf_ds_id}/versions").json()["versions"]
        assert len(dvs) == 2

        models = restarted.get("/api/models/registry").json()["items"]
        assert len(models) == 2

        assert (
            restarted.get(f"/api/models/versions/{clf_mv_id}/integrity").json()["verified"] is True
        )
        assert (
            restarted.get(f"/api/models/versions/{reg_mv_id}/integrity").json()["verified"] is True
        )

        reps = restarted.get("/api/reproductions").json()["items"]
        assert any(
            r["id"] == repro_id and r["verification_status"] == "numerically_consistent"
            for r in reps
        )

        # Edge cases: reference-locked deletion blocked (409), bad import (422), missing (404)
        assert (
            restarted.delete(
                f"/api/lifecycle/artifacts/training/{clf_art_id}", params={"force": True}
            ).status_code
            == 409
        )
        assert (
            restarted.post(
                "/api/experiments/import",
                json={"payload_json": '{"storage_key": "bad"}', "confirmed_review": False},
            ).status_code
            == 422
        )
        assert restarted.get("/api/models/registry/does-not-exist").status_code == 404

        # Archived experiment remains discoverable when include_archived=true
        archived_search = restarted.get(
            "/api/experiments/lifecycle/search", params={"include_archived": True}
        ).json()
        assert any(
            item["id"] == reg_exp_id and item["is_archived"] for item in archived_search["items"]
        )
        assert restarted.get(f"/api/models/registry/{clf_rm_id}").status_code == 200
