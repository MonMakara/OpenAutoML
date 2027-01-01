"""Tests for secure CSV/XLSX batch prediction upload, mapping, strict/partial modes & chunking (Steps 10-11)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.inference.batch_prediction import BatchPredictionService
from app.lifecycle.model_registry import ModelRegistryService
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.services.training_artifact_store import ClassificationArtifactStore


def _seed_fitted_clf(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'batch.db'}",
        storage_dir=tmp_path / "storage",
    )
    db = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()

    train_df = pd.DataFrame(
        {
            "x1": [0.1, 0.2, 0.3, 0.4, 5.0, 5.2, 5.5, 6.0],
            "plan": ["basic", "basic", "pro", "pro", "basic", "pro", "basic", "pro"],
            "y": ["No", "No", "No", "No", "Yes", "Yes", "Yes", "Yes"],
        }
    )
    csv_bytes = train_df.to_csv(index=False).encode("utf-8")
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    lm = TargetLabelManager(problem_type="binary_classification").fit(train_df["y"])
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["x1", "plan"],
        target_column="y",
    )
    pipe.fit(train_df[["x1", "plan"]], lm.transform(train_df["y"]))

    refit = RefitResult(
        model_id="logistic_regression",
        display_name="Logistic Regression",
        label="LR",
        fitted_pipeline=pipe,
        label_manager=lm,
        label_mapping={"classes": [str(c) for c in lm.classes_]},
        input_features=["x1", "plan"],
        output_features=list(pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(train_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )

    with db.session_scope() as session:
        ds = Dataset(
            display_name="Batch DS",
            original_filename="batch.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_bytes),
            sha256_checksum=ds_sha,
            row_count=len(train_df),
            column_count=3,
            status="ready",
        )
        session.add(ds)
        session.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name="Batch Exp",
            problem_type="binary_classification",
            target_column="y",
            config_json="{}",
            status="draft",
        )
        session.add(exp)
        session.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-batch-1",
            name="Run 1",
            problem_type="binary_classification",
            primary_metric="accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        session.add(run)
        session.flush()
        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id="logistic_regression",
            display_name="Logistic Regression",
            label="LR",
            primary_metric_name="accuracy",
            hyperparameters_json="{}",
            status="completed",
        )
        session.add(cand)
        session.flush()

        store = ClassificationArtifactStore(storage)
        stored_art = store.save_refit_artifact(
            refit,
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-batch-1",
        )
        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id="s-batch-1",
            model_id="logistic_regression",
            storage_key=stored_art.storage_key,
            sha256_checksum=stored_art.sha256_checksum,
            size_bytes=stored_art.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(train_df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(stored_art.metadata),
        )
        session.add(art)
        session.commit()
        art_id = art.id

    reg = ModelRegistryService(db_manager=db, storage_service=storage)
    rm = reg.create_registered_model(
        name="Batch Clf",
        problem_type="binary_classification",
        target_column="y",
        initial_artifact_id=art_id,
        initial_artifact_source="training",
    )
    return settings, db, storage, rm["latest_version"]["id"]


def test_batch_prediction_partial_and_strict_modes_preserve_row_order_and_cleanup(
    tmp_path: Path,
) -> None:
    settings, db, storage, mv_id = _seed_fitted_clf(tmp_path)
    svc = BatchPredictionService(db_manager=db, storage_service=storage, settings=settings)

    # Row 1 has invalid numeric value -> partial mode predicts rows 0 & 2 and flags row 1
    batch_csv = b"feat_x1,plan,extra_id\n0.15,basic,id0\nnot_a_number,pro,id1\n5.8,pro,id2\n"

    inspect_info = svc.inspect_uploaded_batch_file(
        model_version_id=mv_id,
        stream=io.BytesIO(batch_csv),
        original_filename="score_me.csv",
    )
    assert inspect_info["row_count"] == 3
    assert inspect_info["missing_features"] == ["x1"]

    staged = svc.stage_batch_prediction(
        model_version_id=mv_id,
        stream=io.BytesIO(batch_csv),
        original_filename="score_me.csv",
        failure_policy="partial",
        column_mapping={"feat_x1": "x1"},
        include_input_columns=True,
        retain_raw_inputs=False,
    )
    done = svc.execute_staged_batch(staged["id"], chunk_size=1)
    assert done["status"] == "partially_completed"
    assert done["input_row_count"] == 3
    assert done["successful_row_count"] == 2
    assert done["failed_row_count"] == 1

    page = svc.get_batch_results_page(staged["id"], limit=10, offset=0)
    rows = page["rows"]
    assert [r["row_index"] for r in rows] == [0, 1, 2]
    assert rows[0]["status"] == "ok" and rows[0]["prediction"] == "No"
    assert rows[1]["status"] == "error" and len(rows[1]["errors"]) >= 1
    assert rows[2]["status"] == "ok" and rows[2]["prediction"] == "Yes"

    # Strict mode rejects the batch if ANY row fails validation
    staged_strict = svc.stage_batch_prediction(
        model_version_id=mv_id,
        stream=io.BytesIO(batch_csv),
        original_filename="score_strict.csv",
        failure_policy="strict",
        column_mapping={"feat_x1": "x1"},
    )
    strict_res = svc.execute_staged_batch(staged_strict["id"])
    assert strict_res["status"] == "failed"
    assert strict_res["successful_row_count"] == 0
    assert strict_res["failed_row_count"] == 1
    db.dispose()
