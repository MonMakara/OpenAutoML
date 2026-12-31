"""Step 6: Unit tests for model-native feature importance."""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.exceptions import ExplainabilityCompatibilityError
from app.ml_engine.explainability.native_importance import compute_native_importance
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def test_native_importance_classification_and_regression(tmp_path: Path) -> None:
    df_cls = pd.DataFrame(
        {
            "signal": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2, 0.3, 10.3],
            "noise": [1.0, 2.0, 1.5, 1.2, 2.1, 1.3, 1.4, 1.9],
            "y": ["a", "a", "a", "b", "b", "b", "a", "b"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df_cls["y"])
    rf_spec = DEFAULT_MODEL_REGISTRY.get("random_forest_classifier")
    rf_pipe = ClassificationTrainingPipeline(
        estimator=RandomForestClassifier(n_estimators=10, random_state=42),
        model_spec=rf_spec,
        selected_features=["signal", "noise"],
        target_column="y",
    )
    rf_pipe.fit(df_cls[["signal", "noise"]], lm.transform(df_cls["y"]))

    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored_rf = store.save_refit_artifact(
        RefitResult(
            model_id="random_forest_classifier",
            display_name=rf_spec.display_name,
            label=rf_spec.display_name,
            fitted_pipeline=rf_pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=rf_pipe.input_features_,
            output_features=rf_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=8,
            held_out_test_row_count=0,
            resampling_summary=None,
            fit_duration_seconds=0.01,
        ),
        training_run_id="r1",
        candidate_id="c1",
        experiment_id="e1",
        dataset_id="d1",
        dataset_checksum="chk1",
        split_id="s1",
    )
    ctx_rf = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored_rf.storage_key, expected_sha256=stored_rf.sha256_checksum
        )
    )
    res_rf = compute_native_importance(ctx_rf)
    assert res_rf["method"] == "native_importance"
    assert res_rf["original_features"][0]["feature"] == "signal"
    assert res_rf["original_features"][0]["rank"] == 1
    assert len(res_rf["limitations"]) >= 3

    # Regression DecisionTree
    df_reg = pd.DataFrame(
        {"x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]}
    )
    dt_spec = DEFAULT_MODEL_REGISTRY.get("decision_tree_regressor")
    dt_pipe = RegressionTrainingPipeline(
        estimator=DecisionTreeRegressor(random_state=42),
        model_spec=dt_spec,
        selected_features=["x1"],
        target_column="y",
    )
    dt_pipe.fit(df_reg[["x1"]], df_reg["y"].to_numpy())
    stored_dt = store.save_refit_artifact(
        RegressionRefitResult(
            model_id="decision_tree_regressor",
            display_name=dt_spec.display_name,
            label=dt_spec.display_name,
            fitted_pipeline=dt_pipe,
            input_features=dt_pipe.input_features_,
            output_features=dt_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=6,
            held_out_test_row_count=0,
            fit_duration_seconds=0.01,
            target_metadata={"target_column": "y"},
            target_transform_method="none",
        ),
        training_run_id="r2",
        candidate_id="c2",
        experiment_id="e2",
        dataset_id="d2",
        dataset_checksum="chk2",
        split_id="s2",
    )
    ctx_dt = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored_dt.storage_key, expected_sha256=stored_dt.sha256_checksum
        )
    )
    res_dt = compute_native_importance(ctx_dt)
    assert res_dt["problem_type"] == "regression"
    assert res_dt["transformed_features"][0]["importance"] == pytest.approx(1.0)

    # Incompatible linear model is rejected
    lr_spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    lr_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=lr_spec,
        selected_features=["signal", "noise"],
        target_column="y",
    )
    lr_pipe.fit(df_cls[["signal", "noise"]], lm.transform(df_cls["y"]))
    stored_lr = store.save_refit_artifact(
        RefitResult(
            model_id="logistic_regression",
            display_name=lr_spec.display_name,
            label=lr_spec.display_name,
            fitted_pipeline=lr_pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=lr_pipe.input_features_,
            output_features=lr_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=8,
            held_out_test_row_count=0,
            resampling_summary=None,
            fit_duration_seconds=0.01,
        ),
        training_run_id="r3",
        candidate_id="c3",
        experiment_id="e3",
        dataset_id="d3",
        dataset_checksum="chk3",
        split_id="s3",
    )
    ctx_lr = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored_lr.storage_key, expected_sha256=stored_lr.sha256_checksum
        )
    )
    with pytest.raises(ExplainabilityCompatibilityError):
        compute_native_importance(ctx_lr)
