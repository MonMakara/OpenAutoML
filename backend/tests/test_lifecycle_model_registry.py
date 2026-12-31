"""Tests for centralized Model Registry, version compatibility & lifecycle governance (AML-120)."""

import io
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.exceptions import ModelRegistryError
from app.lifecycle.model_registry import ModelLifecycleState, ModelRegistryService
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def _seed_training_artifact(
    db: DatabaseManager,
    storage: LocalStorageService,
    *,
    suffix: str,
    problem_type: str = "binary_classification",
    target_column: str = "y",
    features: list[str] | None = None,
) -> tuple[str, str]:
    stored = storage.save_stream(
        "models", io.BytesIO(f"dummy-bundle-{suffix}".encode()), extension=".joblib"
    )
    feats = features or ["x1", "x2"]
    with db.session_scope() as session:
        ds = Dataset(
            id=f"ds-{suffix}",
            display_name=f"DS {suffix}",
            original_filename="d.csv",
            storage_key=f"ds-{suffix}.csv",
            file_format="csv",
            file_size_bytes=50,
            sha256_checksum="a" * 64,
            status="ready",
        )
        session.add(ds)
        session.flush()
        exp = Experiment(
            id=f"exp-{suffix}",
            dataset_id=ds.id,
            dataset_checksum="a" * 64,
            name=f"Exp {suffix}",
            target_column=target_column,
            problem_type=problem_type,
            status="ready_for_training",
            config_json=f'{{"selected_features": {feats!r}}}'.replace("'", '"'),
        )
        session.add(exp)
        session.flush()
        tr = TrainingRun(
            id=f"tr-{suffix}",
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum="a" * 64,
            split_id=f"sp-{suffix}",
            name=f"Run {suffix}",
            problem_type=problem_type,
            profile="fast",
            primary_metric="f1" if problem_type != "regression" else "rmse",
            status="completed",
            current_stage="completed",
            run_config_json="{}",
            snapshot_json="{}",
        )
        session.add(tr)
        session.flush()
        cand = TrainingCandidate(
            id=f"cand-{suffix}",
            training_run_id=tr.id,
            execution_order=0,
            model_id="logistic_regression" if problem_type != "regression" else "ridge_regressor",
            display_name="Logistic Regression" if problem_type != "regression" else "Ridge",
            label="LR",
            status="completed",
            primary_metric_name=tr.primary_metric,
            hyperparameters_json='{"C": 1.0}',
        )
        session.add(cand)
        session.flush()
        art = TrainingArtifact(
            id=f"art-{suffix}",
            training_run_id=tr.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum="a" * 64,
            split_id=f"sp-{suffix}",
            model_id=cand.model_id,
            storage_key=stored.storage_key,
            sha256_checksum=stored.sha256_checksum,
            size_bytes=stored.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=80,
            held_out_test_row_count=20,
            metadata_json=f'{{"selected_features": {feats!r}}}'.replace("'", '"'),
        )
        session.add(art)
    return f"art-{suffix}", stored.storage_key


def test_model_registry_versioning_compatibility_integrity_and_lifecycle(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'reg.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    art1_id, key1 = _seed_training_artifact(db, storage, suffix="1")
    art2_id, _ = _seed_training_artifact(db, storage, suffix="2")
    art_reg_id, _ = _seed_training_artifact(
        db, storage, suffix="reg", problem_type="regression", target_column="price"
    )
    art_schema_id, _ = _seed_training_artifact(db, storage, suffix="schema", features=["x1", "x99"])

    svc = ModelRegistryService(db_manager=db, storage_service=storage)

    # Register model + v1 (without duplicating the .joblib file on disk)
    files_before = set((settings.storage_dir / "models").iterdir())
    reg = svc.create_registered_model(
        name="Churn Predictor",
        problem_type="binary_classification",
        target_column="y",
        initial_artifact_id=art1_id,
    )
    assert reg["version_count"] == 1
    assert set((settings.storage_dir / "models").iterdir()) == files_before
    v1_id = reg["latest_version"]["id"]

    # Incompatible problem type or feature schema rejected!
    with pytest.raises(ModelRegistryError, match="Incompatible problem type"):
        svc.register_version(reg["id"], artifact_id=art_reg_id)
    with pytest.raises(ModelRegistryError, match="Incompatible input feature schema"):
        svc.register_version(reg["id"], artifact_id=art_schema_id)

    # Valid compatible v2 succeeds
    v2 = svc.register_version(reg["id"], artifact_id=art2_id, description="Tuned v2")
    assert v2["version_number"] == 2

    # Validated state requires recorded completed evaluation evidence
    with pytest.raises(ModelRegistryError, match="without recorded completed evaluation evidence"):
        svc.transition_version_lifecycle(v1_id, target_state=ModelLifecycleState.VALIDATED.value)

    # Insert completed evaluation for art1 -> validated succeeds!
    with db.session_scope() as session:
        session.add(
            ModelEvaluation(
                id="ev-reg-1",
                experiment_id="exp-1",
                dataset_id="ds-1",
                dataset_checksum="a" * 64,
                split_id="sp-1",
                artifact_id=art1_id,
                artifact_source="training",
                model_id="logistic_regression",
                display_name="Logistic Regression",
                name="Val Eval",
                problem_type="binary_classification",
                evaluation_source="validation_partition",
                primary_metric="f1",
                primary_metric_value=0.88,
                status="completed",
                idempotency_fingerprint="f" * 64,
            )
        )

    v1_val = svc.transition_version_lifecycle(
        v1_id,
        target_state=ModelLifecycleState.VALIDATED.value,
        evidence_evaluation_id="ev-reg-1",
    )
    assert v1_val["lifecycle_state"] == "validated"

    # Promote v1 to preferred, then v2 to preferred -> v1 demoted automatically with audit log
    svc.transition_version_lifecycle(v1_id, target_state=ModelLifecycleState.PREFERRED.value)
    svc.transition_version_lifecycle(v2["id"], target_state=ModelLifecycleState.PREFERRED.value)
    refreshed = svc.get_registered_model(reg["id"])
    assert refreshed["preferred_version_id"] == v2["id"]
    v1_detail = svc.get_model_version(v1_id)
    assert v1_detail["lifecycle_state"] == "validated"
    assert len(v1_detail["lifecycle_history"]) == 4

    # Integrity verification detects file tampering
    assert svc.verify_version_integrity(v1_id)["verified"] is True
    storage.resolve_safe_path("models", key1).write_bytes(b"tampered")
    assert svc.verify_version_integrity(v1_id)["verified"] is False
