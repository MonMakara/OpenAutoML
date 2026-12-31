"""Integration tests for Milestone 12 REST API endpoints (Step 22)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.database import Base
from app.main import create_app
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'api_m12.db'}",
        storage_dir=tmp_path / "storage",
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.db_manager.engine)
    return TestClient(app)


def _seed_entities(app) -> dict[str, str]:
    storage = app.state.storage_service
    storage.ensure_directories()
    csv_bytes = b"f1,f2,target\n1.0,2.0,0\n2.0,3.0,1\n3.0,4.0,0\n4.0,5.0,1\n"
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    art_bytes = b"trusted-internal-artifact-bytes"
    art_key, _ = storage.save_bytes("models", art_bytes, ".joblib")
    art_sha = hashlib.sha256(art_bytes).hexdigest()

    with app.state.db_manager.session_scope() as db:
        ds = Dataset(
            display_name="API DS",
            original_filename="api.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_bytes),
            sha256_checksum=ds_sha,
            row_count=4,
            column_count=3,
            status="ready",
        )
        db.add(ds)
        db.flush()

        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name="API Exp",
            problem_type="binary_classification",
            target_column="target",
            config_json=json.dumps({"selected_features": ["f1", "f2"]}),
            status="draft",
        )
        db.add(exp)
        db.flush()

        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="split-api-1",
            name="API Run",
            problem_type="binary_classification",
            primary_metric="accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        db.add(run)
        db.flush()

        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id="logistic_regression",
            display_name="Logistic Regression",
            label="Logistic Regression",
            primary_metric_name="accuracy",
            primary_metric_value=0.91,
            hyperparameters_json="{}",
            status="completed",
        )
        db.add(cand)
        db.flush()

        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="split-api-1",
            model_id="logistic_regression",
            storage_key=art_key,
            sha256_checksum=art_sha,
            size_bytes=len(art_bytes),
            refit_partitions_json='["train"]',
            refit_row_count=3,
            held_out_test_row_count=1,
            metadata_json=json.dumps({"input_features": ["f1", "f2"]}),
        )
        db.add(art)
        db.flush()

        ev = ModelEvaluation(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="split-api-1",
            training_run_id=run.id,
            candidate_or_trial_id=cand.id,
            artifact_id=art.id,
            artifact_source="training",
            model_id="logistic_regression",
            display_name="Logistic Regression",
            name="Held-out Eval",
            problem_type="binary_classification",
            evaluation_source="held_out_test",
            primary_metric="accuracy",
            primary_metric_value=0.9,
            status="completed",
            is_immutable=True,
            idempotency_fingerprint="fp-api-1",
        )
        db.add(ev)
        db.commit()
        return {
            "dataset_id": ds.id,
            "experiment_id": exp.id,
            "run_id": run.id,
            "artifact_id": art.id,
            "evaluation_id": ev.id,
        }


def test_lifecycle_dataset_versions_registry_lineage_export_import_and_guards(
    tmp_path: Path,
) -> None:
    with _make_client(tmp_path) as client:
        ids = _seed_entities(client.app)
        ds_id = ids["dataset_id"]
        exp_id = ids["experiment_id"]
        art_id = ids["artifact_id"]

        # 1. Dataset versions: list (lazy v1), upload v2, compare, inspect deps
        r = client.get(f"/api/datasets/{ds_id}/versions")
        assert r.status_code == 200
        v1 = r.json()["versions"][0]
        assert "storage_key" not in v1

        v2_csv = b"f1,f2,target\n1.0,2.0,0\n2.0,3.0,1\n3.0,4.0,0\n4.0,5.0,1\n5.0,6.0,0\n"
        r = client.post(
            f"/api/datasets/{ds_id}/versions",
            files={"file": ("api_v2.csv", v2_csv, "text/csv")},
            data={"description": "Added row 5", "activate": "false"},
        )
        assert r.status_code == 201, r.text
        v2 = r.json()
        assert v2["version_number"] == 2
        assert "storage_key" not in v2

        r = client.get(
            f"/api/datasets/{ds_id}/versions/compare",
            params={"base_version_id": v1["id"], "target_version_id": v2["id"]},
        )
        assert r.status_code == 200
        assert r.json()["compatibility"] == "compatible_schema"

        # 2. Experiment lifecycle: search, overview, pin/notes, archive/restore, timeline, lineage
        r = client.patch(
            f"/api/experiments/{exp_id}/metadata",
            json={"is_pinned": True, "notes": "Baseline <b>ok</b><script>bad()</script>"},
        )
        assert r.status_code == 200
        assert r.json()["is_pinned"] is True

        r = client.get("/api/experiments/lifecycle/search", params={"pinned_only": True})
        assert r.status_code == 200
        assert r.json()["total"] == 1

        r = client.post(f"/api/experiments/{exp_id}/archive", json={"reason": "Pause"})
        assert r.status_code == 200 and r.json()["is_archived"] is True

        r = client.post(f"/api/experiments/{exp_id}/restore")
        assert r.status_code == 200 and r.json()["is_archived"] is False

        r = client.get(f"/api/experiments/{exp_id}/timeline")
        assert r.status_code == 200 and r.json()["total"] >= 1

        r = client.get(f"/api/experiments/{exp_id}/lineage")
        assert r.status_code == 200 and len(r.json()["nodes"]) >= 3

        # 3. Tags & sanitized notes
        r = client.post(f"/api/lifecycle/experiment/{exp_id}/tags", json={"tag": "Baseline v1"})
        assert r.status_code == 201
        r = client.post(
            f"/api/lifecycle/experiment/{exp_id}/notes",
            json={
                "title": "Review",
                "content": "Safe <script>x</script>",
                "category": "observation",
            },
        )
        assert r.status_code == 201
        assert "<script>" not in r.json()["content"]

        # 4. Model Registry, Lifecycle Transition, Integrity, Model Card & Reference Guard
        r = client.post(
            "/api/models/registry",
            json={
                "name": "API Classifier",
                "problem_type": "binary_classification",
                "target_column": "target",
                "initial_artifact_id": art_id,
                "initial_artifact_source": "training",
            },
        )
        assert r.status_code == 201, r.text
        rm = r.json()
        mv_id = rm["latest_version"]["id"]
        assert "storage_key" not in rm["latest_version"]

        r = client.patch(
            f"/api/models/versions/{mv_id}/lifecycle",
            json={"target_state": "validated", "reason": "Passed held-out"},
        )
        assert r.status_code == 200 and r.json()["lifecycle_state"] == "validated"

        r = client.get(f"/api/models/versions/{mv_id}/integrity")
        assert r.status_code == 200 and r.json()["verified"] is True

        r = client.get(f"/api/models/versions/{mv_id}/card", params={"format": "markdown"})
        assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "API Classifier" in r.text

        # Reference-aware deletion blocks deleting artifact referenced by active model version (409)
        r = client.delete(f"/api/lifecycle/artifacts/training/{art_id}", params={"force": True})
        assert r.status_code == 409
        assert r.json()["code"] == "ARTIFACT_REFERENCE_CONFLICT"

        # 5. Export + Untrusted Import Preview & Confirmation Gate
        r = client.get(f"/api/experiments/{exp_id}/export", params={"format": "json_config"})
        assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "attachment" in r.headers["content-disposition"]
        exported_json = r.text
        assert "storage_key" not in exported_json

        r = client.post(
            "/api/experiments/import",
            json={
                "payload_json": exported_json,
                "target_dataset_id": ds_id,
                "confirmed_review": False,
            },
        )
        assert r.status_code == 200
        assert r.json()["valid"] is True

        r = client.post(
            "/api/experiments/import",
            json={
                "payload_json": exported_json,
                "target_dataset_id": ds_id,
                "confirmed_review": True,
                "name_override": "Imported Draft",
            },
        )
        assert r.status_code == 200
        assert r.json()["name"] == "Imported Draft"
        assert r.json()["status"] == "draft"

        # Malicious import returns clean 422 without stack trace
        r = client.post(
            "/api/experiments/import",
            json={
                "payload_json": '{"storage_key": "/etc/passwd"}',
                "target_dataset_id": ds_id,
                "confirmed_review": False,
            },
        )
        assert r.status_code == 422

        # 6. Historical comparison & Reproduction preflight
        r = client.post(
            "/api/experiments/compare-historical",
            json={"training_run_ids": [ids["run_id"]], "model_version_ids": [mv_id]},
        )
        assert r.status_code == 200
        assert len(r.json()["entries"]) == 2

        r = client.post(
            "/api/reproductions/preflight",
            json={
                "reference_run_type": "training",
                "reference_run_id": ids["run_id"],
                "mode": "reproduce_selected_model",
            },
        )
        assert r.status_code == 200
        assert "ready" in r.json()

        # 7. Missing entity returns clean 404
        r = client.get("/api/models/registry/nonexistent-id")
        assert r.status_code == 404
        assert r.json()["code"] == "LIFECYCLE_NOT_FOUND"
