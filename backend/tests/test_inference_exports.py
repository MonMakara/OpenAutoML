"""Tests for portable model package ZIP, Python pipeline, metadata export & parity verification (Steps 16, 17, 19, 21)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.inference.exporter import ModelExportService
from app.lifecycle.model_registry import ModelRegistryService
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.configuration import TargetTransformConfig
from app.ml_engine.training.regression import models as _reg_models  # noqa: F401
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.ml_engine.training.regression.target_transforms import (
    wrap_regressor_with_target_transform,
)
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.services.training_artifact_store import ClassificationArtifactStore


def _seed_clf_and_reg(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'exports.db'}",
        storage_dir=tmp_path / "storage",
    )
    db = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()
    store = ClassificationArtifactStore(storage)

    # 1. Classification
    clf_df = pd.DataFrame(
        {
            "hours": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
            "group": ["A", "B", "A", "B", "A", "B"],
            "outcome": ["No", "No", "No", "Yes", "Yes", "Yes"],
        }
    )
    clf_csv = clf_df.to_csv(index=False).encode("utf-8")
    clf_ds_key, _ = storage.save_bytes("datasets", clf_csv, ".csv")
    clf_sha = hashlib.sha256(clf_csv).hexdigest()

    lm = TargetLabelManager(problem_type="binary_classification").fit(clf_df["outcome"])
    clf_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["hours", "group"],
        target_column="outcome",
    )
    clf_pipe.fit(clf_df[["hours", "group"]], lm.transform(clf_df["outcome"]))
    clf_refit = RefitResult(
        model_id="logistic_regression",
        display_name="Logistic Regression",
        label="LR",
        fitted_pipeline=clf_pipe,
        label_manager=lm,
        label_mapping={"classes": [str(c) for c in lm.classes_]},
        input_features=["hours", "group"],
        output_features=list(clf_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(clf_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )

    # 2. Regression with log1p target transform
    reg_df = pd.DataFrame(
        {
            "size": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "price": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )
    y_reg = reg_df["price"].to_numpy(dtype=np.float64)
    wrapped_est, _ = wrap_regressor_with_target_transform(
        Ridge(alpha=0.1), TargetTransformConfig(method="log1p"), y_reg
    )
    reg_pipe = RegressionTrainingPipeline(
        estimator=wrapped_est,
        model_spec=DEFAULT_MODEL_REGISTRY.get("linear_regression"),
        selected_features=["size"],
        target_column="price",
    )
    reg_pipe.fit(reg_df[["size"]], y_reg)
    reg_refit = RegressionRefitResult(
        model_id="linear_regression",
        display_name="Ridge (log1p)",
        label="Ridge",
        fitted_pipeline=reg_pipe,
        input_features=["size"],
        output_features=list(reg_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(reg_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        target_transform_method="log1p",
        target_metadata={"units": "USD"},
        warnings=[],
    )

    with db.session_scope() as session:
        ds = Dataset(
            display_name="Export DS",
            original_filename="exp.csv",
            storage_key=clf_ds_key,
            file_format="csv",
            file_size_bytes=len(clf_csv),
            sha256_checksum=clf_sha,
            row_count=len(clf_df),
            column_count=3,
            status="ready",
        )
        session.add(ds)
        session.flush()

        exp1 = Experiment(
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            name="Clf Export Exp",
            problem_type="binary_classification",
            target_column="outcome",
            config_json="{}",
            status="draft",
        )
        exp2 = Experiment(
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            name="Reg Export Exp",
            problem_type="regression",
            target_column="price",
            config_json="{}",
            status="draft",
        )
        session.add_all([exp1, exp2])
        session.flush()

        r1 = TrainingRun(
            experiment_id=exp1.id,
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            split_id="s-1",
            name="R1",
            problem_type="binary_classification",
            primary_metric="accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        r2 = TrainingRun(
            experiment_id=exp2.id,
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            split_id="s-2",
            name="R2",
            problem_type="regression",
            primary_metric="r2",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        session.add_all([r1, r2])
        session.flush()

        c1 = TrainingCandidate(
            training_run_id=r1.id,
            model_id="logistic_regression",
            display_name="LR",
            label="LR",
            primary_metric_name="accuracy",
            hyperparameters_json="{}",
            status="completed",
        )
        c2 = TrainingCandidate(
            training_run_id=r2.id,
            model_id="linear_regression",
            display_name="Ridge",
            label="Ridge",
            primary_metric_name="r2",
            hyperparameters_json="{}",
            status="completed",
        )
        session.add_all([c1, c2])
        session.flush()

        s_clf = store.save_refit_artifact(
            clf_refit,
            training_run_id=r1.id,
            candidate_id=c1.id,
            experiment_id=exp1.id,
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            split_id="s-1",
        )
        s_reg = store.save_refit_artifact(
            reg_refit,
            training_run_id=r2.id,
            candidate_id=c2.id,
            experiment_id=exp2.id,
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            split_id="s-2",
        )
        a1 = TrainingArtifact(
            training_run_id=r1.id,
            candidate_id=c1.id,
            experiment_id=exp1.id,
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            split_id="s-1",
            model_id="logistic_regression",
            storage_key=s_clf.storage_key,
            sha256_checksum=s_clf.sha256_checksum,
            size_bytes=s_clf.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(clf_df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(s_clf.metadata),
        )
        a2 = TrainingArtifact(
            training_run_id=r2.id,
            candidate_id=c2.id,
            experiment_id=exp2.id,
            dataset_id=ds.id,
            dataset_checksum=clf_sha,
            split_id="s-2",
            model_id="linear_regression",
            storage_key=s_reg.storage_key,
            sha256_checksum=s_reg.sha256_checksum,
            size_bytes=s_reg.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(reg_df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(s_reg.metadata),
        )
        session.add_all([a1, a2])
        session.commit()
        a1_id, a2_id = a1.id, a2.id

    reg_svc = ModelRegistryService(db_manager=db, storage_service=storage)
    rm1 = reg_svc.create_registered_model(
        name="Clf Export Model",
        problem_type="binary_classification",
        target_column="outcome",
        initial_artifact_id=a1_id,
        initial_artifact_source="training",
    )
    rm2 = reg_svc.create_registered_model(
        name="Reg Export Model",
        problem_type="regression",
        target_column="price",
        initial_artifact_id=a2_id,
        initial_artifact_source="training",
    )
    return settings, db, storage, rm1["latest_version"]["id"], rm2["latest_version"]["id"]


def test_portable_package_python_and_metadata_exports_verify_parity_and_checksums(
    tmp_path: Path,
) -> None:
    settings, db, storage, clf_mv_id, reg_mv_id = _seed_clf_and_reg(tmp_path)
    svc = ModelExportService(db_manager=db, storage_service=storage, settings=settings)

    # 1. Complete OpenAutoML Model Package (Classification)
    staged = svc.stage_export(clf_mv_id, export_format="openautoml_package")
    done = svc.execute_staged_export(staged["id"])
    assert done["status"] == "completed"
    assert done["parity_verification"]["status"] == "verified"
    assert done["parity_verification"]["label_mismatch_count"] == 0
    assert done["parity_verification"]["tested_observations"] >= 3

    zip_bytes, media, fname = svc.read_export_download(staged["id"])
    assert media == "application/zip" and fname.endswith("_package.zip")

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        expected = {
            "OpenAutoML-Model/manifest.json",
            "OpenAutoML-Model/model_card.json",
            "OpenAutoML-Model/model_card.md",
            "OpenAutoML-Model/input_schema.json",
            "OpenAutoML-Model/output_schema.json",
            "OpenAutoML-Model/model_configuration.json",
            "OpenAutoML-Model/preprocessing_configuration.json",
            "OpenAutoML-Model/environment.json",
            "OpenAutoML-Model/checksums.json",
            "OpenAutoML-Model/requirements.txt",
            "OpenAutoML-Model/README.md",
            "OpenAutoML-Model/model/fitted_pipeline.joblib",
            "OpenAutoML-Model/examples/predict.py",
            "OpenAutoML-Model/examples/batch_predict.py",
            "OpenAutoML-Model/examples/sample_input.json",
            "OpenAutoML-Model/examples/api_requests.py",
            "OpenAutoML-Model/examples/curl_examples.sh",
        }
        assert expected.issubset(names)

        # Verify every file's SHA-256 matches checksums.json and zero OS paths leaked
        checksums_doc = json.loads(zf.read("OpenAutoML-Model/checksums.json").decode("utf-8"))
        for file_path, expected_sha in checksums_doc["files"].items():
            assert hashlib.sha256(zf.read(file_path)).hexdigest() == expected_sha
        manifest_text = zf.read("OpenAutoML-Model/manifest.json").decode("utf-8")
        assert str(tmp_path) not in manifest_text

    # 2. Trusted Python Pipeline Export (Regression with log1p target transform parity!)
    reg_staged = svc.stage_export(reg_mv_id, export_format="python_pipeline")
    reg_done = svc.execute_staged_export(reg_staged["id"])
    assert reg_done["status"] == "completed"
    assert reg_done["parity_verification"]["status"] == "verified"
    assert reg_done["parity_verification"]["max_abs_diff"] <= 1e-5

    # 3. Metadata-Only Export (non-executable JSON)
    meta_staged = svc.stage_export(clf_mv_id, export_format="metadata_only")
    meta_done = svc.execute_staged_export(meta_staged["id"])
    assert meta_done["status"] == "completed"
    assert meta_done["parity_verification"]["status"] == "not_applicable"
    meta_bytes, meta_media, _ = svc.read_export_download(meta_staged["id"])
    assert meta_media.startswith("application/json")
    parsed = json.loads(meta_bytes.decode("utf-8"))
    assert parsed["manifest"]["export_format"] == "metadata_only"

    db.dispose()
