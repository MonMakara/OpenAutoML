"""Tests for reference-aware deletion and archival lifecycle management (Step 21)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.lifecycle.dataset_versions import DatasetVersionService
from app.lifecycle.exceptions import ArtifactReferenceError
from app.lifecycle.model_registry import ModelRegistryService
from app.lifecycle.reference_lifecycle import ReferenceLifecycleService
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.job import BackgroundJob
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def test_reference_aware_guards_for_artifacts_and_dataset_versions(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ref.db'}",
        storage_dir=tmp_path / "storage",
    )
    db_manager = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db_manager.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()

    csv_v1 = b"x1,x2,target\n1,2,0\n3,4,1\n"
    key_v1, _ = storage.save_bytes("datasets", csv_v1, ".csv")

    with db_manager.session_scope() as db:
        ds = Dataset(
            display_name="Ref DS",
            original_filename="ref.csv",
            storage_key=key_v1,
            file_format="csv",
            file_size_bytes=len(csv_v1),
            sha256_checksum=hashlib.sha256(csv_v1).hexdigest(),
            row_count=2,
            column_count=3,
            status="ready",
        )
        db.add(ds)
        db.commit()
        ds_id = ds.id

    dv_svc = DatasetVersionService(
        db_manager=db_manager, storage_service=storage, settings=settings
    )
    v1_id = dv_svc.ensure_initial_version(ds_id)
    v2 = dv_svc.upload_new_version(
        ds_id,
        stream=io.BytesIO(b"x1,x2,target\n1,2,0\n3,4,1\n5,6,0\n"),
        original_filename="ref_v2.csv",
        activate=False,
    )

    with db_manager.session_scope() as db:
        exp = Experiment(
            dataset_id=ds_id,
            dataset_checksum=v2["sha256_checksum"],
            dataset_version_id=v2["id"],
            name="Ref Exp",
            problem_type="binary_classification",
            target_column="target",
            config_json=json.dumps({"selected_features": ["x1", "x2"]}),
            status="draft",
        )
        db.add(exp)
        db.flush()

        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_checksum=v2["sha256_checksum"],
            split_id="split-ref-1",
            name="Run 1",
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
            hyperparameters_json="{}",
            status="completed",
        )
        db.add(cand)
        db.flush()

        art_bytes = b"fake-pipeline-bytes"
        art_key, _ = storage.save_bytes("models", art_bytes, ".joblib")
        artifact = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_checksum=v2["sha256_checksum"],
            split_id="split-ref-1",
            model_id="logistic_regression",
            storage_key=art_key,
            sha256_checksum=hashlib.sha256(art_bytes).hexdigest(),
            size_bytes=len(art_bytes),
            refit_partitions_json='["train"]',
            refit_row_count=2,
            held_out_test_row_count=1,
            metadata_json=json.dumps({"input_features": ["x1", "x2"]}),
        )
        db.add(artifact)
        db.flush()

        ev = ModelEvaluation(
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_checksum=v2["sha256_checksum"],
            split_id="split-ref-1",
            training_run_id=run.id,
            candidate_or_trial_id=cand.id,
            artifact_id=artifact.id,
            artifact_source="training",
            model_id="logistic_regression",
            display_name="Logistic Regression",
            name="Held-out Eval",
            problem_type="binary_classification",
            evaluation_source="held_out_test",
            primary_metric="accuracy",
            primary_metric_value=0.95,
            status="completed",
            is_immutable=True,
            idempotency_fingerprint="fp-ref-1",
        )
        db.add(ev)
        db.commit()
        exp_id, art_id, ev_id = exp.id, artifact.id, ev.id

    reg_svc = ModelRegistryService(db_manager=db_manager, storage_service=storage)
    rm = reg_svc.create_registered_model(
        name="Ref Model",
        problem_type="binary_classification",
        target_column="target",
    )
    mv = reg_svc.register_version(
        rm["id"],
        artifact_source="training",
        artifact_id=art_id,
    )

    ref_svc = ReferenceLifecycleService(db_manager=db_manager, storage_service=storage)

    # 1. Inspecting artifact reports active model version and immutable evaluation
    art_deps = ref_svc.inspect_dependencies("training_artifact", art_id)
    assert art_deps["can_safely_delete"] is False
    assert len(art_deps["active_model_versions"]) == 1
    assert len(art_deps["immutable_evaluations"]) == 1

    # 2. Attempting to delete artifact referenced by active model version is strictly blocked
    with pytest.raises(ArtifactReferenceError, match="non-archived registered model"):
        ref_svc.safe_delete_artifact("training", art_id, force=True)
    assert storage.exists("models", art_key) is True

    # 3. Active background job blocks deletion even after archiving model
    with db_manager.session_scope() as db:
        job = BackgroundJob(
            job_type="evaluation",
            display_name="Active eval",
            entity_id=ev_id,
            dataset_id=ds_id,
            experiment_id=exp_id,
            status="running",
        )
        db.add(job)
        db.commit()
        job_id = job.id

    reg_svc.transition_version_lifecycle(mv["id"], target_state="archived", reason="Retiring")

    with pytest.raises(ArtifactReferenceError, match="active background jobs"):
        ref_svc.safe_delete_artifact("training", art_id, force=True)
    with pytest.raises(ArtifactReferenceError, match="active background jobs"):
        ref_svc.safe_delete_dataset_version(ds_id, v2["id"], force=True)

    # 4. Complete job; deleting artifact without force still respects immutable evaluation
    with db_manager.session_scope() as db:
        j = db.get(BackgroundJob, job_id)
        j.status = "completed"
        db.commit()

    with pytest.raises(ArtifactReferenceError, match="immutable evaluation"):
        ref_svc.safe_delete_artifact("training", art_id, force=False)

    # With force=True (and archived model + no active jobs), binary is deleted, eval preserved
    art_res = ref_svc.safe_delete_artifact("training", art_id, force=True)
    assert art_res["stored_file_deleted"] is True
    assert art_res["immutable_evaluations_preserved"] == 1
    assert storage.exists("models", art_key) is False

    # 5. Deleting dataset version v2 with force=True removes unshared file & marks status='missing'
    dv_res = ref_svc.safe_delete_dataset_version(ds_id, v2["id"], force=True)
    assert dv_res["status"] == "missing"
    assert dv_res["stored_file_deleted"] is True
    assert storage.exists("datasets", key_v1) is True
    assert v1_id != v2["id"]

    with db_manager.session_scope() as db:
        assert db.get(ModelEvaluation, ev_id) is not None
    db_manager.dispose()
