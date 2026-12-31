"""Tests for forward & backward artifact lineage provenance & missing reference detection (AML-120)."""

from pathlib import Path

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.lifecycle.lineage import ArtifactLineageService
from app.lifecycle.model_registry import ModelRegistryService
from app.models.evaluation import ModelEvaluation
from tests.test_lifecycle_model_registry import _seed_training_artifact


def test_artifact_lineage_traces_real_entities_and_flags_missing_references(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'lineage.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(storage_dir=tmp_path / "storage", database_url=db_url)
    storage = LocalStorageService(settings.storage_dir)
    storage.ensure_directories()
    db = DatabaseManager(database_url=db_url)

    art_id, _ = _seed_training_artifact(db, storage, suffix="lin1")
    with db.session_scope() as session:
        session.add(
            ModelEvaluation(
                id="ev-lin-1",
                experiment_id="exp-lin1",
                dataset_id="ds-lin1",
                dataset_checksum="a" * 64,
                split_id="sp-lin1",
                artifact_id=art_id,
                artifact_source="training",
                model_id="logistic_regression",
                display_name="Logistic Regression",
                name="Eval Lin",
                problem_type="binary_classification",
                evaluation_source="validation_partition",
                primary_metric="f1",
                primary_metric_value=0.91,
                status="completed",
                idempotency_fingerprint="e" * 64,
            )
        )

    reg = ModelRegistryService(db_manager=db, storage_service=storage).create_registered_model(
        name="Lineage Model",
        problem_type="binary_classification",
        target_column="y",
        initial_artifact_id=art_id,
    )
    mv_id = reg["latest_version"]["id"]

    lin_svc = ArtifactLineageService(db)
    mv_graph = lin_svc.get_model_version_lineage(mv_id)
    node_types = {n["entity_type"] for n in mv_graph["nodes"]}
    assert "dataset" in node_types
    assert "experiment" in node_types
    assert "training_run" in node_types
    assert "training_artifact" in node_types
    assert "model_version" in node_types
    assert "model_evaluation" in node_types
    # Missing DatasetSplit record (`sp-lin1` wasn't inserted) is explicitly reported as missing!
    assert any(m["entity_type"] == "dataset_split" for m in mv_graph["missing_references"])

    exp_graph = lin_svc.get_experiment_lineage("exp-lin1")
    assert exp_graph["node_count"] >= 5
    assert exp_graph["edge_count"] >= 4
