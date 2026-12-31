"""Step 7: Unit tests for linear model coefficient explanations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.common import ExplanationOutputSpace
from app.ml_engine.explainability.exceptions import ExplainabilityCompatibilityError
from app.ml_engine.explainability.linear_coefficients import compute_linear_coefficients
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def test_linear_coefficients_binary_multiclass_transformed_regression_and_rbf_rejection(
    tmp_path: Path,
) -> None:
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))

    # 1. Binary LogisticRegression
    df_bin = pd.DataFrame(
        {
            "pos_sig": [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0],
            "neg_sig": [3.0, 2.0, 1.0, -1.0, -2.0, -3.0],
            "y": ["no", "no", "no", "yes", "yes", "yes"],
        }
    )
    lm_bin = TargetLabelManager(problem_type="binary_classification").fit(df_bin["y"])
    lr_spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    lr_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=lr_spec,
        selected_features=["pos_sig", "neg_sig"],
        target_column="y",
    )
    lr_pipe.fit(df_bin[["pos_sig", "neg_sig"]], lm_bin.transform(df_bin["y"]))
    s_lr = store.save_refit_artifact(
        RefitResult(
            model_id="logistic_regression",
            display_name=lr_spec.display_name,
            label=lr_spec.display_name,
            fitted_pipeline=lr_pipe,
            label_manager=lm_bin,
            label_mapping=lm_bin.to_dict(),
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
    res_lr = compute_linear_coefficients(ctx_lr, target_class="yes")
    assert res_lr["output_space"] == ExplanationOutputSpace.LOG_ODDS.value
    assert res_lr["target_class"] == "yes"
    by_feat = {c["feature"]: c for c in res_lr["coefficients"]}
    assert by_feat["num__pos_sig"]["direction"] == "positive"
    assert by_feat["num__neg_sig"]["direction"] == "negative"

    # 2. TransformedTargetRegressor Ridge -> transformed_target output space
    df_reg = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 8.0, 16.0, 32.0]})
    ridge_spec = DEFAULT_MODEL_REGISTRY.get("ridge_regressor")
    ttr = TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1)
    ridge_pipe = RegressionTrainingPipeline(
        estimator=ttr,
        model_spec=ridge_spec,
        selected_features=["x"],
        target_column="y",
    )
    ridge_pipe.fit(df_reg[["x"]], df_reg["y"].to_numpy())
    s_ridge = store.save_refit_artifact(
        RegressionRefitResult(
            model_id="ridge_regressor",
            display_name=ridge_spec.display_name,
            label=ridge_spec.display_name,
            fitted_pipeline=ridge_pipe,
            input_features=ridge_pipe.input_features_,
            output_features=ridge_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=5,
            held_out_test_row_count=0,
            fit_duration_seconds=0.01,
            target_metadata={"target_column": "y"},
            target_transform_method="log1p",
        ),
        training_run_id="r2",
        candidate_id="c2",
        experiment_id="e2",
        dataset_id="d2",
        dataset_checksum="chk2",
        split_id="s2",
    )
    ctx_ridge = build_artifact_context(
        store.load_verified_artifact(
            storage_key=s_ridge.storage_key, expected_sha256=s_ridge.sha256_checksum
        )
    )
    res_ridge = compute_linear_coefficients(ctx_ridge)
    assert res_ridge["output_space"] == ExplanationOutputSpace.TRANSFORMED_TARGET.value
    assert "log1p" in (res_ridge["preprocessing_context"]["target_transform_note"] or "")

    # 3. SVC(kernel="rbf") rejected
    svc_spec = DEFAULT_MODEL_REGISTRY.get("svc")
    svc_pipe = ClassificationTrainingPipeline(
        estimator=SVC(kernel="rbf"),
        model_spec=svc_spec,
        selected_features=["pos_sig", "neg_sig"],
        target_column="y",
    )
    svc_pipe.fit(df_bin[["pos_sig", "neg_sig"]], lm_bin.transform(df_bin["y"]))
    s_svc = store.save_refit_artifact(
        RefitResult(
            model_id="svc",
            display_name=svc_spec.display_name,
            label=svc_spec.display_name,
            fitted_pipeline=svc_pipe,
            label_manager=lm_bin,
            label_mapping=lm_bin.to_dict(),
            input_features=svc_pipe.input_features_,
            output_features=svc_pipe.output_features_,
            effective_hyperparameters={"kernel": "rbf"},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=6,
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
    ctx_svc = build_artifact_context(
        store.load_verified_artifact(
            storage_key=s_svc.storage_key, expected_sha256=s_svc.sha256_checksum
        )
    )
    with pytest.raises(ExplainabilityCompatibilityError, match="kernel='rbf'"):
        compute_linear_coefficients(ctx_svc)
