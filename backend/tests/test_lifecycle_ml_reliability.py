"""Machine learning reliability, provenance & honesty audit tests for Milestone 12 (Step 32)."""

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
from app.lifecycle.exceptions import ModelRegistryError
from app.lifecycle.experiment_lifecycle import ExperimentLifecycleService
from app.lifecycle.historical_comparison import HistoricalComparisonService
from app.lifecycle.lineage import ArtifactLineageService
from app.lifecycle.model_cards import ModelCardService
from app.lifecycle.model_registry import ModelRegistryService
from app.lifecycle.reproduction_verification import REPRODUCIBILITY_LIMITATIONS_DISCLOSURE
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment, ExperimentSnapshot
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun


def test_ml_reliability_provenance_honesty_and_compatibility_invariants(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ml_rel.db'}",
        storage_dir=tmp_path / "storage",
    )
    db_manager = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db_manager.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()

    # 1. Immutable dataset versions preserve v1 checksum when v2 is uploaded & activated
    csv_v1 = b"a,b,target\n1.0,2.0,0\n3.0,4.0,1\n5.0,6.0,0\n7.0,8.0,1\n"
    sha_v1 = hashlib.sha256(csv_v1).hexdigest()
    key_v1, _ = storage.save_bytes("datasets", csv_v1, ".csv")

    with db_manager.session_scope() as db:
        ds = Dataset(
            display_name="Reliability DS",
            original_filename="rel.csv",
            storage_key=key_v1,
            file_format="csv",
            file_size_bytes=len(csv_v1),
            sha256_checksum=sha_v1,
            row_count=4,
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
        stream=io.BytesIO(b"a,b,target\n1.0,2.0,0\n3.0,4.0,1\n9.0,10.0,1\n"),
        original_filename="rel_v2.csv",
        activate=True,
    )
    v1_after = dv_svc.get_version(ds_id, v1_id)
    assert v1_after["sha256_checksum"] == sha_v1
    assert v2["sha256_checksum"] != sha_v1

    # 2. Experiment snapshot remains immutable across metadata/archive/restore operations
    with db_manager.session_scope() as db:
        exp = Experiment(
            dataset_id=ds_id,
            dataset_checksum=sha_v1,
            dataset_version_id=v1_id,
            name="Reliability Exp",
            problem_type="binary_classification",
            target_column="target",
            config_json=json.dumps({"selected_features": ["a", "b"]}),
            status="draft",
        )
        db.add(exp)
        db.flush()

        snap_payload = json.dumps({"target_column": "target", "selected_features": ["a", "b"]})
        snap = ExperimentSnapshot(
            experiment_id=exp.id,
            experiment_version=1,
            dataset_id=ds_id,
            dataset_checksum=sha_v1,
            snapshot_sha256=hashlib.sha256(snap_payload.encode()).hexdigest(),
            snapshot_json=snap_payload,
        )
        db.add(snap)
        db.flush()

        run_v1 = TrainingRun(
            experiment_id=exp.id,
            snapshot_id=snap.id,
            dataset_id=ds_id,
            dataset_checksum=sha_v1,
            split_id="split-v1",
            name="Run on v1",
            problem_type="binary_classification",
            primary_metric="f1",
            run_config_json="{}",
            snapshot_json=snap_payload,
            status="completed",
        )
        run_v2 = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_checksum=v2["sha256_checksum"],
            split_id="split-v2",
            name="Run on v2",
            problem_type="binary_classification",
            primary_metric="f1",
            run_config_json="{}",
            snapshot_json=snap_payload,
            status="completed",
        )
        db.add_all([run_v1, run_v2])
        db.flush()

        cand1 = TrainingCandidate(
            training_run_id=run_v1.id,
            model_id="logistic_regression",
            display_name="LR",
            label="LR",
            primary_metric_name="f1",
            primary_metric_value=0.88,
            hyperparameters_json="{}",
            status="completed",
        )
        cand2 = TrainingCandidate(
            training_run_id=run_v2.id,
            model_id="random_forest_classifier",
            display_name="RF",
            label="RF",
            primary_metric_name="f1",
            primary_metric_value=0.92,
            hyperparameters_json="{}",
            status="completed",
        )
        db.add_all([cand1, cand2])
        db.flush()

        b1, b2 = b"art-v1-bytes", b"art-v2-bytes"
        k1, _ = storage.save_bytes("models", b1, ".joblib")
        k2, _ = storage.save_bytes("models", b2, ".joblib")
        art1 = TrainingArtifact(
            training_run_id=run_v1.id,
            candidate_id=cand1.id,
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_checksum=sha_v1,
            split_id="split-v1",
            model_id="logistic_regression",
            storage_key=k1,
            sha256_checksum=hashlib.sha256(b1).hexdigest(),
            size_bytes=len(b1),
            refit_partitions_json='["train"]',
            refit_row_count=3,
            held_out_test_row_count=1,
            metadata_json=json.dumps({"input_features": ["a", "b"]}),
        )
        art_incompat_schema = TrainingArtifact(
            training_run_id=run_v2.id,
            candidate_id=cand2.id,
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_checksum=v2["sha256_checksum"],
            split_id="split-v2",
            model_id="random_forest_classifier",
            storage_key=k2,
            sha256_checksum=hashlib.sha256(b2).hexdigest(),
            size_bytes=len(b2),
            refit_partitions_json='["train"]',
            refit_row_count=2,
            held_out_test_row_count=1,
            metadata_json=json.dumps({"input_features": ["a", "b", "extra_col"]}),
        )
        db.add_all([art1, art_incompat_schema])
        db.commit()
        exp_id, snap_id = exp.id, snap.id
        run_v1_id, run_v2_id = run_v1.id, run_v2.id
        art1_id, art2_id = art1.id, art_incompat_schema.id

    exp_svc = ExperimentLifecycleService(db_manager)
    exp_svc.update_metadata(exp_id, name="Renamed Exp", notes="Updated notes")
    exp_svc.archive_experiment(exp_id, reason="Check immutability")
    exp_svc.restore_experiment(exp_id)
    with db_manager.session_scope() as db:
        snap_after = db.get(ExperimentSnapshot, snap_id)
        assert snap_after is not None and snap_after.snapshot_json == snap_payload

    # 3. Registry enforces input schema compatibility & evidence-gated validation + non-deployment notice
    reg_svc = ModelRegistryService(db_manager=db_manager, storage_service=storage)
    rm = reg_svc.create_registered_model(
        name="Reliability Classifier",
        problem_type="binary_classification",
        target_column="target",
        initial_artifact_id=art1_id,
        initial_artifact_source="training",
    )
    mv1 = rm["latest_version"]
    assert "NOT imply automated production deployment" in mv1["lifecycle_notice"]

    # Incompatible input schema rejected
    with pytest.raises(ModelRegistryError, match="input feature schema"):
        reg_svc.register_version(rm["id"], artifact_id=art2_id, artifact_source="training")

    # Cannot transition to validated without recorded evaluation evidence
    with pytest.raises(ModelRegistryError, match="evaluation evidence"):
        reg_svc.transition_version_lifecycle(mv1["id"], target_state="validated")

    # Record genuine completed evaluation -> validation now succeeds
    with db_manager.session_scope() as db:
        ev = ModelEvaluation(
            experiment_id=exp_id,
            dataset_id=ds_id,
            dataset_checksum=sha_v1,
            split_id="split-v1",
            training_run_id=run_v1_id,
            artifact_id=art1_id,
            artifact_source="training",
            model_id="logistic_regression",
            display_name="LR",
            name="CV Eval",
            problem_type="binary_classification",
            evaluation_source="cross_validation",
            primary_metric="f1",
            primary_metric_value=0.88,
            status="completed",
            idempotency_fingerprint="fp-ml-rel-1",
        )
        db.add(ev)
        db.commit()

    mv1_val = reg_svc.transition_version_lifecycle(mv1["id"], target_state="validated")
    assert mv1_val["lifecycle_state"] == "validated"

    # 4. Model Card separates auto facts vs user descriptions and never fabricates missing data
    card_svc = ModelCardService(db_manager)
    card = card_svc.build_model_card(mv1["id"])
    assert "auto_generated_facts" in card
    assert "user_provided_descriptions" in card
    assert "disclaimers" in card
    assert "suitability" in card["disclaimers"]
    assert "fairness_assessment" in card["disclaimers"]
    # Missing environment snapshot must be honestly None/unrecorded, not fabricated
    assert card["auto_generated_facts"]["environment"] is None

    # 5. Lineage DAG is acyclic & includes dataset -> experiment -> run -> artifact -> model version
    lin = ArtifactLineageService(db_manager).get_model_version_lineage(mv1["id"])
    node_types = {n["entity_type"] for n in lin["nodes"]}
    assert {"dataset", "experiment", "training_run", "training_artifact", "model_version"}.issubset(
        node_types
    )
    # Verify DAG acyclicity via Kahn's algorithm
    adj: dict[str, list[str]] = {n["node_id"]: [] for n in lin["nodes"]}
    indeg: dict[str, int] = {n["node_id"]: 0 for n in lin["nodes"]}
    for edge in lin["edges"]:
        if edge["source"] in adj and edge["target"] in indeg:
            adj[edge["source"]].append(edge["target"])
            indeg[edge["target"]] += 1
    queue = [nid for nid, deg in indeg.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    assert visited == len(lin["nodes"]), "Lineage graph must be strictly acyclic (DAG)"

    # 6. Historical comparison refuses to rank runs across different dataset checksums/splits
    cmp_res = HistoricalComparisonService(db_manager).compare_historical_entries(
        training_run_ids=[run_v1_id, run_v2_id]
    )
    assert cmp_res["directly_comparable"] is False
    assert cmp_res["ranking_allowed"] is False
    assert len(cmp_res["incompatibility_reasons"]) >= 1
    for entry in cmp_res["entries"]:
        assert entry.get("rank") is None

    # 7. Honest reproducibility disclosure string is non-empty and disclaims bit-for-bit guarantee
    assert "bit-for-bit" in REPRODUCIBILITY_LIMITATIONS_DISCLOSURE.lower()

    db_manager.dispose()
