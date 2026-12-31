"""Step 3: Unit tests for trusted fitted artifact integration (no refitting)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.exceptions import ExplainabilityCompatibilityError
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.exceptions import ArtifactIntegrityError
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def _make_cls_bundle(tmp_path: Path) -> tuple[TrainingArtifactStore, str, dict, pd.DataFrame]:
    df = pd.DataFrame(
        {
            "age": [22, 35, 45, 28, 52, 31, 40, 26],
            "region": ["north", "south", "north", "east", "south", "east", "north", "south"],
            "churn": ["no", "yes", "yes", "no", "yes", "no", "yes", "no"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["churn"])
    y = lm.transform(df["churn"])
    prep = PreprocessingConfig(
        name="prep",
        target_column="churn",
        steps=[
            PreprocessingStepConfig(
                id="ohe",
                category="encoding",
                operation="one_hot_encode",
                columns=["region"],
                params={"handle_unknown": "ignore"},
            )
        ],
    )
    spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=spec,
        selected_features=["age", "region"],
        target_column="churn",
        preprocessing_config=prep,
    )
    pipe.fit(df[["age", "region"]], y)
    refit_res = RefitResult(
        model_id="logistic_regression",
        display_name=spec.display_name,
        label=spec.display_name,
        fitted_pipeline=pipe,
        label_manager=lm,
        label_mapping=lm.to_dict(),
        input_features=pipe.input_features_,
        output_features=pipe.output_features_,
        effective_hyperparameters={"max_iter": 200},
        applied_adjustments=[],
        warnings=[],
        refit_partitions_used=["train"],
        refit_row_count=len(df),
        held_out_test_row_count=2,
        resampling_summary=None,
        fit_duration_seconds=0.05,
    )
    storage = LocalStorageService(tmp_path / "storage")
    store = TrainingArtifactStore(storage)
    stored = store.save_refit_artifact(
        refit_res,
        training_run_id="run-1",
        candidate_id="cand-1",
        experiment_id="exp-1",
        dataset_id="ds-1",
        dataset_checksum="abc123",
        split_id="split-1",
    )
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key,
        expected_sha256=stored.sha256_checksum,
        expected_dataset_checksum="abc123",
    )
    return store, stored.storage_key, bundle, df


def test_build_artifact_context_from_verified_classification_bundle(tmp_path: Path) -> None:
    store, storage_key, bundle, df = _make_cls_bundle(tmp_path)
    ctx = build_artifact_context(
        bundle,
        artifact_id="art-1",
        expected_dataset_id="ds-1",
        expected_dataset_checksum="abc123",
        expected_experiment_id="exp-1",
        expected_split_id="split-1",
    )
    assert ctx.task_family == "classification"
    assert ctx.problem_type == "binary_classification"
    assert ctx.class_names == ("no", "yes")
    assert ctx.input_features == ("age", "region")
    assert len(ctx.output_features) >= 3

    X_trans, out_names = ctx.transform_to_model_input(df[["age", "region"]])
    assert X_trans.shape == (len(df), len(out_names))
    preds = ctx.predict_original(df[["age", "region"]])
    proba = ctx.predict_proba_original(df[["age", "region"]])
    assert preds.shape == (len(df),)
    assert proba is not None and proba.shape == (len(df), 2)

    # Dataset mismatch is rejected
    with pytest.raises(ExplainabilityCompatibilityError, match="dataset_id"):
        build_artifact_context(bundle, expected_dataset_id="other-ds")

    # Tampered SHA-256 is rejected before deserialization
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.load_verified_artifact(
            storage_key=storage_key,
            expected_sha256="0" * 64,
        )


def test_build_artifact_context_unwraps_transformed_target_regressor(tmp_path: Path) -> None:
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [10.0, 20.0, 30.0, 40.0, 50.0]})
    spec = DEFAULT_MODEL_REGISTRY.get("ridge_regressor")
    ttr = TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1)
    pipe = RegressionTrainingPipeline(
        estimator=ttr,
        model_spec=spec,
        selected_features=["x1"],
        target_column="y",
    )
    pipe.fit(df[["x1"]], df["y"].to_numpy())
    refit_res = RegressionRefitResult(
        model_id="ridge_regressor",
        display_name=spec.display_name,
        label=spec.display_name,
        fitted_pipeline=pipe,
        input_features=pipe.input_features_,
        output_features=pipe.output_features_,
        effective_hyperparameters={},
        applied_adjustments=[],
        warnings=[],
        refit_partitions_used=["train"],
        refit_row_count=5,
        held_out_test_row_count=1,
        fit_duration_seconds=0.02,
        target_metadata={"target_column": "y"},
        target_transform_method="log1p",
    )
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        refit_res,
        training_run_id="run-r1",
        candidate_id="cand-r1",
        experiment_id="exp-r1",
        dataset_id="ds-r1",
        dataset_checksum="def456",
        split_id="split-r1",
    )
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key,
        expected_sha256=stored.sha256_checksum,
    )
    ctx = build_artifact_context(bundle)
    assert ctx.task_family == "regression"
    assert ctx.is_target_transformed is True
    assert ctx.target_transform_method == "log1p"
    assert isinstance(ctx.fitted_estimator, Ridge)
    assert ctx.predict_proba_original(df[["x1"]]) is None
