"""Step 11: Unit tests for local prediction explanations and waterfall data."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.common import ExplanationOutputSpace
from app.ml_engine.explainability.local_explanations import explain_local_prediction
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def test_local_explanation_linear_classification_and_rf_regression(tmp_path: Path) -> None:
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))

    # 1. LogisticRegression local explanation (additive log-odds + probabilities)
    df_cls = pd.DataFrame(
        {
            "x1": [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0],
            "x2": [0.5, 0.4, 0.3, -0.3, -0.4, -0.5],
            "y": ["no", "no", "no", "yes", "yes", "yes"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df_cls["y"])
    lr_spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    lr_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=lr_spec,
        selected_features=["x1", "x2"],
        target_column="y",
    )
    lr_pipe.fit(df_cls[["x1", "x2"]], lm.transform(df_cls["y"]))
    s_lr = store.save_refit_artifact(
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
            refit_row_count=6,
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
    ctx_lr = build_artifact_context(
        store.load_verified_artifact(
            storage_key=s_lr.storage_key, expected_sha256=s_lr.sha256_checksum
        )
    )
    obs = df_cls.iloc[[5]][["x1", "x2"]]
    bg = df_cls[["x1", "x2"]]
    res_lr = explain_local_prediction(
        ctx_lr, obs, bg, method="linear_contribution", target_class="yes"
    )
    assert res_lr["predicted_class"] == "yes"
    assert res_lr["probabilities"] is not None
    assert res_lr["probabilities"]["yes"] > 0.5
    assert res_lr["output_space"] == ExplanationOutputSpace.LOG_ODDS.value
    assert abs(res_lr["waterfall"]["final_value"] - res_lr["waterfall"]["steps"][-1]["end"]) < 1e-4

    # 2. RandomForestRegressor local marginal sensitivity fallback
    df_reg = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    rf_spec = DEFAULT_MODEL_REGISTRY.get("random_forest_regressor")
    rf_pipe = RegressionTrainingPipeline(
        estimator=RandomForestRegressor(n_estimators=10, random_state=42),
        model_spec=rf_spec,
        selected_features=["a", "b"],
        target_column="y",
    )
    rf_pipe.fit(df_reg[["a", "b"]], df_reg["y"].to_numpy())
    s_rf = store.save_refit_artifact(
        RegressionRefitResult(
            model_id="random_forest_regressor",
            display_name=rf_spec.display_name,
            label=rf_spec.display_name,
            fitted_pipeline=rf_pipe,
            input_features=rf_pipe.input_features_,
            output_features=rf_pipe.output_features_,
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
    ctx_rf = build_artifact_context(
        store.load_verified_artifact(
            storage_key=s_rf.storage_key, expected_sha256=s_rf.sha256_checksum
        )
    )
    res_rf = explain_local_prediction(
        ctx_rf, df_reg.iloc[[5]][["a", "b"]], df_reg[["a", "b"]], method="auto"
    )
    assert res_rf["probabilities"] is None
    assert res_rf["output_space"] == ExplanationOutputSpace.RAW_PREDICTION.value
    assert len(res_rf["contributions"]) == 2
