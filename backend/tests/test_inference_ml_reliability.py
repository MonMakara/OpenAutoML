"""Machine learning reliability & training-inference parity audit tests (Step 32 / AML-130)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import LinearSVC

from app.core.config import Settings
from app.core.database import Base, DatabaseManager
from app.core.storage import LocalStorageService
from app.inference.batch_prediction import BatchPredictionService
from app.inference.exceptions import ModelExportError
from app.inference.exporter import ModelExportService
from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import RegisteredModelResolver
from app.inference.predictor import predict_single_record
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


def _setup_env(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ml_rel.db'}",
        storage_dir=tmp_path / "storage",
    )
    db = DatabaseManager(settings.database_url)
    Base.metadata.create_all(db.engine)
    storage = LocalStorageService(base_dir=settings.storage_dir)
    storage.ensure_directories()
    return settings, db, storage


def _register_artifact(
    db: DatabaseManager,
    storage: LocalStorageService,
    *,
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    model_id: str,
    refit: RefitResult | RegressionRefitResult,
    model_name: str,
    existing_registered_model_id: str | None = None,
) -> tuple[str, str, str, str]:
    store = ClassificationArtifactStore(storage)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_key, _ = storage.save_bytes("datasets", csv_bytes, ".csv")
    ds_sha = hashlib.sha256(csv_bytes).hexdigest()

    with db.session_scope() as session:
        ds = Dataset(
            display_name=f"{model_name}_ds",
            original_filename=f"{model_name}.csv",
            storage_key=ds_key,
            file_format="csv",
            file_size_bytes=len(csv_bytes),
            sha256_checksum=ds_sha,
            row_count=len(df),
            column_count=len(df.columns),
            status="ready",
        )
        session.add(ds)
        session.flush()
        exp = Experiment(
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            name=f"{model_name}_exp",
            problem_type=problem_type,
            target_column=target_col,
            config_json="{}",
            status="draft",
        )
        session.add(exp)
        session.flush()
        run = TrainingRun(
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id=f"s-{model_name}",
            name=f"{model_name}_run",
            problem_type=problem_type,
            primary_metric="r2" if problem_type == "regression" else "accuracy",
            run_config_json="{}",
            snapshot_json="{}",
            status="completed",
        )
        session.add(run)
        session.flush()
        cand = TrainingCandidate(
            training_run_id=run.id,
            model_id=model_id,
            display_name=model_id,
            label=model_id,
            primary_metric_name="r2" if problem_type == "regression" else "accuracy",
            hyperparameters_json="{}",
            status="completed",
        )
        session.add(cand)
        session.flush()
        saved = store.save_refit_artifact(
            refit,
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id=f"s-{model_name}",
        )
        art = TrainingArtifact(
            training_run_id=run.id,
            candidate_id=cand.id,
            experiment_id=exp.id,
            dataset_id=ds.id,
            dataset_checksum=ds_sha,
            split_id=f"s-{model_name}",
            model_id=model_id,
            storage_key=saved.storage_key,
            sha256_checksum=saved.sha256_checksum,
            size_bytes=saved.size_bytes,
            refit_partitions_json='["train"]',
            refit_row_count=len(df),
            held_out_test_row_count=0,
            metadata_json=json.dumps(saved.metadata),
        )
        session.add(art)
        session.commit()
        art_id = art.id
        art_key = saved.storage_key
        art_sha = saved.sha256_checksum

    reg = ModelRegistryService(db_manager=db, storage_service=storage)
    if existing_registered_model_id is None:
        rm = reg.create_registered_model(
            name=model_name,
            problem_type=problem_type,
            target_column=target_col,
            initial_artifact_id=art_id,
            initial_artifact_source="training",
        )
        return rm["id"], rm["versions"][0]["id"], art_key, art_sha
    mv = reg.register_version(
        existing_registered_model_id,
        artifact_id=art_id,
        artifact_source="training",
    )
    return existing_registered_model_id, mv["id"], art_key, art_sha


def test_ml_reliability_zero_refit_ordering_threshold_and_alias_pinning(tmp_path: Path):
    settings, db, storage = _setup_env(tmp_path)
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 7.0, 8.0, 9.0, 10.0],
            "x2": [10.0, 20.0, 15.0, 25.0, 60.0, 70.0, 80.0, 90.0],
            "cat": ["A", "B", "A", "B", "A", "B", "A", "B"],
            "y": ["Neg", "Neg", "Neg", "Neg", "Pos", "Pos", "Pos", "Pos"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    pipe1 = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["x1", "x2", "cat"],
        target_column="y",
    )
    pipe1.fit(df[["x1", "x2", "cat"]], lm.transform(df["y"]))
    refit1 = RefitResult(
        model_id="logistic_regression",
        display_name="LR v1",
        label="LR v1",
        fitted_pipeline=pipe1,
        label_manager=lm,
        label_mapping={"classes": [str(c) for c in lm.classes_]},
        input_features=["x1", "x2", "cat"],
        output_features=list(pipe1.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )
    rm_id, v1_id, art1_key, art1_sha = _register_artifact(
        db,
        storage,
        df=df,
        target_col="y",
        problem_type="binary_classification",
        model_id="logistic_regression",
        refit=refit1,
        model_name="BinaryParityModel",
    )
    _, v2_id, _, _ = _register_artifact(
        db,
        storage,
        df=df,
        target_col="y",
        problem_type="binary_classification",
        model_id="logistic_regression",
        refit=refit1,
        model_name="BinaryParityModel-v2",
        existing_registered_model_id=rm_id,
    )

    reg = ModelRegistryService(db_manager=db, storage_service=storage)
    reg.transition_version_lifecycle(v1_id, target_state="preferred", reason="Initial preferred")

    resolver = RegisteredModelResolver(db_manager=db, storage_service=storage)
    ctx = resolver.resolve_by_version_id(v1_id)
    bundle = resolver.load_bundle(ctx)
    schema = derive_prediction_input_schema(ctx, bundle)

    # 1. Zero refitting invariant: poison .fit on loaded pipeline and estimator
    def _forbid_fit(*_args, **_kwargs):
        raise AssertionError("Refitting is strictly forbidden during inference!")

    bundle["pipeline"].fit = _forbid_fit
    bundle["pipeline"].estimator.fit = _forbid_fit

    # 2. Arbitrary JSON feature key order produces identical prediction & probabilities
    r_a = predict_single_record(
        {"x1": 5.2, "x2": 40.0, "cat": "A"}, ctx=ctx, bundle=bundle, schema=schema
    )
    r_b = predict_single_record(
        {"cat": "A", "x2": 40.0, "x1": 5.2}, ctx=ctx, bundle=bundle, schema=schema
    )
    assert r_a["prediction"] == r_b["prediction"]
    assert r_a["probabilities"] == r_b["probabilities"]
    assert abs(sum(r_a["probabilities"].values()) - 1.0) < 1e-6

    # 3. Decision threshold enforcement on marginal input
    r_low_thr = predict_single_record(
        {"x1": 5.2, "x2": 40.0, "cat": "A"},
        ctx=ctx,
        bundle=bundle,
        schema=schema,
        decision_threshold_override=0.01,
    )
    r_high_thr = predict_single_record(
        {"x1": 5.2, "x2": 40.0, "cat": "A"},
        ctx=ctx,
        bundle=bundle,
        schema=schema,
        decision_threshold_override=0.99,
    )
    assert r_low_thr["prediction"] == "Pos"
    assert r_high_thr["prediction"] == "Neg"

    # 4. Preferred-alias immutability: stage batch pinned to v1, switch preferred -> v2, execute!
    batch_svc = BatchPredictionService(
        db_manager=db, storage_service=storage, settings=settings, resolver=resolver
    )
    batch_csv = b"x1,x2,cat\n1.0,10.0,A\n9.5,85.0,B\n"
    staged = batch_svc.stage_batch_prediction(
        model_version_id=v1_id,
        stream=io.BytesIO(batch_csv),
        original_filename="pin_test.csv",
        failure_policy="strict",
    )
    # Now mutate preferred alias to v2 BEFORE batch execution
    reg.transition_version_lifecycle(v2_id, target_state="preferred", reason="Promote v2")
    completed = batch_svc.execute_staged_batch(staged["id"])
    assert completed["status"] == "completed"
    assert completed["model_version_id"] == v1_id
    assert completed["artifact_checksum"] == art1_sha
    assert completed["successful_row_count"] == 2

    # 5. Original model artifact bytes untouched on disk
    disk_bytes = storage.resolve_safe_path("models", art1_key).read_bytes()
    assert hashlib.sha256(disk_bytes).hexdigest() == art1_sha


def test_ml_reliability_multiclass_nonprob_svc_and_regression_target_transform(tmp_path: Path):
    settings, db, storage = _setup_env(tmp_path)
    resolver = RegisteredModelResolver(db_manager=db, storage_service=storage)

    # A. Multiclass classification (3 classes)
    mc_df = pd.DataFrame(
        {
            "v1": [0.1, 0.2, 0.3, 5.0, 5.2, 5.4, 10.0, 10.1, 10.2],
            "v2": [1.0, 1.1, 0.9, 5.0, 4.9, 5.1, 0.2, 0.3, 0.1],
            "species": ["Cat", "Cat", "Cat", "Dog", "Dog", "Dog", "Bird", "Bird", "Bird"],
        }
    )
    mc_lm = TargetLabelManager(problem_type="multiclass_classification").fit(mc_df["species"])
    mc_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=300),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["v1", "v2"],
        target_column="species",
    )
    mc_pipe.fit(mc_df[["v1", "v2"]], mc_lm.transform(mc_df["species"]))
    mc_refit = RefitResult(
        model_id="logistic_regression",
        display_name="MC LR",
        label="MC LR",
        fitted_pipeline=mc_pipe,
        label_manager=mc_lm,
        label_mapping={"classes": [str(c) for c in mc_lm.classes_]},
        input_features=["v1", "v2"],
        output_features=list(mc_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(mc_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )
    _, mc_vid, _, _ = _register_artifact(
        db,
        storage,
        df=mc_df,
        target_col="species",
        problem_type="multiclass_classification",
        model_id="logistic_regression",
        refit=mc_refit,
        model_name="MulticlassModel",
    )
    mc_ctx = resolver.resolve_by_version_id(mc_vid)
    mc_bundle = resolver.load_bundle(mc_ctx)
    mc_schema = derive_prediction_input_schema(mc_ctx, mc_bundle)
    mc_out = predict_single_record(
        {"v1": 5.1, "v2": 5.0}, ctx=mc_ctx, bundle=mc_bundle, schema=mc_schema
    )
    assert mc_out["prediction"] == "Dog"
    assert set(mc_out["probabilities"].keys()) == {"Cat", "Dog", "Bird"}
    assert abs(sum(mc_out["probabilities"].values()) - 1.0) < 1e-6
    assert max(mc_out["probabilities"], key=mc_out["probabilities"].get) == mc_out["prediction"]

    # B. LinearSVC: must NEVER invent fake probabilities
    svc_df = pd.DataFrame(
        {
            "z": [1.0, 2.0, 3.0, 8.0, 9.0, 10.0],
            "cls": ["No", "No", "No", "Yes", "Yes", "Yes"],
        }
    )
    svc_lm = TargetLabelManager(problem_type="binary_classification").fit(svc_df["cls"])
    svc_pipe = ClassificationTrainingPipeline(
        estimator=LinearSVC(max_iter=500),
        model_spec=DEFAULT_MODEL_REGISTRY.get("svc"),
        selected_features=["z"],
        target_column="cls",
    )
    svc_pipe.fit(svc_df[["z"]], svc_lm.transform(svc_df["cls"]))
    svc_refit = RefitResult(
        model_id="svc",
        display_name="LinearSVC",
        label="LinearSVC",
        fitted_pipeline=svc_pipe,
        label_manager=svc_lm,
        label_mapping={"classes": [str(c) for c in svc_lm.classes_]},
        input_features=["z"],
        output_features=list(svc_pipe.output_features_),
        effective_hyperparameters={},
        applied_adjustments=[],
        refit_partitions_used=["train"],
        refit_row_count=len(svc_df),
        held_out_test_row_count=0,
        fit_duration_seconds=0.01,
        resampling_summary=None,
        warnings=[],
    )
    _, svc_vid, _, _ = _register_artifact(
        db,
        storage,
        df=svc_df,
        target_col="cls",
        problem_type="binary_classification",
        model_id="svc",
        refit=svc_refit,
        model_name="LinearSVCModel",
    )
    svc_ctx = resolver.resolve_by_version_id(svc_vid)
    svc_bundle = resolver.load_bundle(svc_ctx)
    svc_schema = derive_prediction_input_schema(svc_ctx, svc_bundle)
    svc_out = predict_single_record({"z": 9.5}, ctx=svc_ctx, bundle=svc_bundle, schema=svc_schema)
    assert svc_out["prediction"] == "Yes"
    assert svc_out["probabilities"] is None
    assert svc_out["probability_source"] is None
    assert svc_out["decision_score"] is not None

    # C. Regression with log1p target transform: original target units + parity + ONNX refusal
    reg_df = pd.DataFrame(
        {
            "area": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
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
        selected_features=["area"],
        target_column="price",
    )
    reg_pipe.fit(reg_df[["area"]], y_reg)
    reg_refit = RegressionRefitResult(
        model_id="linear_regression",
        display_name="Ridge log1p",
        label="Ridge log1p",
        fitted_pipeline=reg_pipe,
        input_features=["area"],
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
    _, reg_vid, _, _ = _register_artifact(
        db,
        storage,
        df=reg_df,
        target_col="price",
        problem_type="regression",
        model_id="linear_regression",
        refit=reg_refit,
        model_name="Log1pRegressor",
    )
    reg_ctx = resolver.resolve_by_version_id(reg_vid)
    reg_bundle = resolver.load_bundle(reg_ctx)
    reg_schema = derive_prediction_input_schema(reg_ctx, reg_bundle)
    reg_out = predict_single_record(
        {"area": 30.0}, ctx=reg_ctx, bundle=reg_bundle, schema=reg_schema
    )
    # Must be in original price units (~300), NOT log1p(~5.7)!
    assert 150.0 < float(reg_out["prediction"]) < 450.0
    assert reg_out["target_transform_method"] == "log1p"

    # Export parity must pass for target-transformed regression, while ONNX refuses honestly
    exp_svc = ModelExportService(
        db_manager=db, storage_service=storage, settings=settings, resolver=resolver
    )
    staged_zip = exp_svc.stage_export(reg_vid, export_format="openautoml_package")
    done_zip = exp_svc.execute_staged_export(staged_zip["id"])
    assert done_zip["parity_verification"]["status"] == "verified"
    assert done_zip["parity_verification"]["max_abs_diff"] <= 1e-5

    with pytest.raises(ModelExportError, match="target transformation 'log1p'"):
        exp_svc.stage_export(reg_vid, export_format="onnx")
