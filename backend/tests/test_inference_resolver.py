"""Tests for registered model resolution, alias pinning, archived policy & tamper checks (Step 2)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.inference.exceptions import (
    InferenceArtifactError,
    InferenceNotFoundError,
    ModelResolutionError,
)
from app.inference.model_resolver import RegisteredModelResolver
from app.lifecycle.model_registry import ModelRegistryService
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def _seed_model(tmp_path: Path):
    db_manager = DatabaseManager(f"sqlite:///{tmp_path / 'resolver.db'}")
    Base.metadata.create_all(db_manager.engine)
    storage = LocalStorageService(base_dir=tmp_path / "storage")
    storage.ensure_directories()

    csv_raw = b"x1,x2,y\n1,2,0\n3,4,1\n"
    ds_key, _ = storage.save_bytes("datasets", csv_raw, ".csv")
    ds_sha = hashlib.sha256(csv_raw).hexdigest()

    art_bytes = b"verified-model-bytes-v1"
    art_key, art_path = storage.save_bytes("models", art_bytes, ".joblib")
    art_sha = hashlib.sha256(art_bytes).hexdigest()

    with db_manager.session_scope() as db:
        ds = Dataset(
            display_name="Res DS",
            original_filename="res.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_raw),
            sha256_checksum=ds_sha,
            row_count=2,
            column_count=3,
            status="ready",
        )
        db.add(ds)
        db.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name="Res Exp",
            problem_type="binary_classification",
            target_column="y",
            config_json="{}",
            status="draft",
        )
        db.add(exp)
        db.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-res-1",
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
            label="LR",
            primary_metric_name="accuracy",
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
            split_id="s-res-1",
            model_id="logistic_regression",
            storage_key=art_key,
            sha256_checksum=art_sha,
            size_bytes=len(art_bytes),
            refit_partitions_json='["train"]',
            refit_row_count=2,
            held_out_test_row_count=0,
            metadata_json=json.dumps(
                {
                    "input_features": ["x1", "x2"],
                    "dependency_versions": {"scikit_learn": "0.0.1-drift"},
                }
            ),
        )
        db.add(art)
        db.commit()
        art_id = art.id

    reg = ModelRegistryService(db_manager=db_manager, storage_service=storage)
    rm = reg.create_registered_model(
        name="Resolver Model",
        problem_type="binary_classification",
        target_column="y",
        initial_artifact_id=art_id,
        initial_artifact_source="training",
    )
    return db_manager, storage, reg, rm, rm["latest_version"], art_id, art_path


def test_model_resolution_preferred_alias_archived_policy_and_tamper_detection(
    tmp_path: Path,
) -> None:
    db_manager, storage, reg, rm, mv, art_id, art_path = _seed_model(tmp_path)
    resolver = RegisteredModelResolver(db_manager=db_manager, storage_service=storage)

    # 1. Resolve explicit version ID
    ctx = resolver.resolve_by_version_id(mv["id"])
    assert ctx.model_version_id == mv["id"]
    assert ctx.resolution_source == "version_id"
    assert ctx.input_features == ("x1", "x2")
    assert any("scikit-learn 0.0.1-drift" in w for w in ctx.dependency_warnings)
    public = ctx.to_public_dict()
    assert "artifact_storage_key" not in public

    # 2. Preferred alias fails cleanly before preferred is set
    with pytest.raises(ModelResolutionError, match="no preferred version"):
        resolver.resolve_by_registered_model(rm["id"])

    # Set preferred -> alias resolves to immutable version ID
    reg.transition_version_lifecycle(mv["id"], target_state="preferred", reason="Best dev model")
    pref_ctx = resolver.resolve_by_registered_model(rm["id"])
    assert pref_ctx.model_version_id == mv["id"]
    assert pref_ctx.resolution_source == "preferred_alias"

    # 3. Direct internal artifact resolution
    art_ctx = resolver.resolve_by_artifact("training", art_id)
    assert art_ctx.artifact_id == art_id
    assert art_ctx.resolution_source == "internal_artifact"

    # 4. Missing version raises InferenceNotFoundError
    with pytest.raises(InferenceNotFoundError):
        resolver.resolve_by_version_id("does-not-exist")

    # 5. Archived policy blocks by default, allows with explicit allow_archived=True
    reg.transition_version_lifecycle(mv["id"], target_state="archived", reason="Retiring")
    with pytest.raises(ModelResolutionError, match="archived"):
        resolver.resolve_by_version_id(mv["id"])
    archived_ctx = resolver.resolve_by_version_id(mv["id"], allow_archived=True)
    assert archived_ctx.lifecycle_state == "archived"

    # 6. Tampered artifact bytes on disk fail SHA-256 verification
    art_path.write_bytes(b"CORRUPTED-BYTES")
    with pytest.raises(InferenceArtifactError, match="SHA-256"):
        resolver.resolve_by_version_id(mv["id"], allow_archived=True)

    db_manager.dispose()
