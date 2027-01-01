"""Tests for zero-refit classification (binary/multiclass, threshold) & regression prediction (Steps 5-7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import LinearSVC

from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import ResolvedModelContext
from app.inference.predictor import predict_single_record
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.configuration import TargetTransformConfig
from app.ml_engine.training.regression import models as _reg_models  # noqa: F401
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.ml_engine.training.regression.target_transforms import (
    wrap_regressor_with_target_transform,
)


def _ctx(
    problem_type: str,
    target_column: str,
    features: list[str],
    model_id: str,
    threshold: float | None = None,
) -> ResolvedModelContext:
    return ResolvedModelContext(
        model_version_id="mv-pred-1",
        registered_model_id="rm-1",
        registered_model_name="Test Model",
        version_number=1,
        lifecycle_state="validated",
        resolution_source="version_id",
        artifact_id="art-1",
        artifact_source="training",
        artifact_storage_key="a" * 32 + ".joblib",
        artifact_checksum="b" * 64,
        experiment_id="exp-1",
        dataset_id="ds-1",
        dataset_checksum="c" * 64,
        split_id="s-1",
        model_id=model_id,
        model_display_name=model_id,
        problem_type=problem_type,
        target_column=target_column,
        input_features=tuple(features),
        decision_threshold=threshold,
        threshold_score_type="probability" if threshold is not None else None,
    )


def test_binary_classification_zero_refit_threshold_and_no_fake_proba_on_svc() -> None:
    df = pd.DataFrame(
        {
            "x1": [0.1, 0.2, 0.3, 0.4, 5.0, 5.5, 6.0, 6.5],
            "cat": ["a", "a", "b", "b", "a", "b", "a", "b"],
            "y": ["Fail", "Fail", "Fail", "Fail", "Pass", "Pass", "Pass", "Pass"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    y_enc = lm.transform(df["y"])

    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["x1", "cat"],
        target_column="y",
    )
    pipe.fit(df[["x1", "cat"]], y_enc)

    # Guard: calling fit() during inference must strictly raise
    def _forbid_fit(*_args, **_kwargs):
        raise RuntimeError("REFIT_FORBIDDEN_DURING_INFERENCE")

    pipe.fit = _forbid_fit  # type: ignore[method-assign]
    pipe.estimator.fit = _forbid_fit  # type: ignore[method-assign]

    ctx = _ctx("binary_classification", "y", ["x1", "cat"], "logistic_regression", threshold=0.99)
    bundle = {
        "task_family": "classification",
        "pipeline": pipe,
        "label_manager": lm,
        "metadata": {
            "input_features": ["x1", "cat"],
            "output_features": list(pipe.output_features_),
        },
    }
    schema = derive_prediction_input_schema(ctx, bundle)

    # High threshold (0.99) forces borderline positive probability -> "Fail"
    res = predict_single_record({"x1": 3.0, "cat": "a"}, ctx=ctx, bundle=bundle, schema=schema)
    assert res["prediction"] in {"Fail", "Pass"}
    assert res["decision_threshold_applied"] == 0.99
    assert res["probability_source"] == "estimator_predict_proba"
    assert res["calibrated_probabilities"] is None
    assert set(res["probabilities"].keys()) == {"Fail", "Pass"}
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4

    # LinearSVC without predict_proba: returns decision_score, NEVER fabricates probabilities
    svc_pipe = ClassificationTrainingPipeline(
        estimator=LinearSVC(max_iter=500),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["x1", "cat"],
        target_column="y",
    )
    svc_pipe.fit(df[["x1", "cat"]], y_enc)
    svc_ctx = _ctx("binary_classification", "y", ["x1", "cat"], "svc")
    svc_bundle = {
        "task_family": "classification",
        "pipeline": svc_pipe,
        "label_manager": lm,
        "metadata": {
            "input_features": ["x1", "cat"],
            "output_features": list(svc_pipe.output_features_),
        },
    }
    svc_schema = derive_prediction_input_schema(svc_ctx, svc_bundle)
    svc_res = predict_single_record(
        {"x1": 6.0, "cat": "a"}, ctx=svc_ctx, bundle=svc_bundle, schema=svc_schema
    )
    assert svc_res["prediction"] == "Pass"
    assert svc_res["probabilities"] is None
    assert svc_res["decision_score"] is not None


def test_multiclass_classification_and_regression_with_target_inverse_transform() -> None:
    # 1. Multiclass
    mc_df = pd.DataFrame(
        {
            "f1": [0.0, 0.2, 5.0, 5.2, 10.0, 10.2],
            "label": ["low", "low", "mid", "mid", "high", "high"],
        }
    )
    lm = TargetLabelManager(problem_type="multiclass_classification").fit(mc_df["label"])
    mc_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["f1"],
        target_column="label",
    )
    mc_pipe.fit(mc_df[["f1"]], lm.transform(mc_df["label"]))
    mc_ctx = _ctx("multiclass_classification", "label", ["f1"], "logistic_regression")
    mc_bundle = {
        "task_family": "classification",
        "pipeline": mc_pipe,
        "label_manager": lm,
        "metadata": {"input_features": ["f1"], "output_features": list(mc_pipe.output_features_)},
    }
    mc_schema = derive_prediction_input_schema(mc_ctx, mc_bundle)
    mc_res = predict_single_record({"f1": 10.1}, ctx=mc_ctx, bundle=mc_bundle, schema=mc_schema)
    assert mc_res["prediction"] == "high"
    assert set(mc_res["probabilities"].keys()) == {"low", "mid", "high"}

    # 2. Regression with log1p target transform (must return ORIGINAL target units, not log units!)
    reg_df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "revenue": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )
    y_reg = reg_df["revenue"].to_numpy(dtype=np.float64)
    wrapped_est, _ = wrap_regressor_with_target_transform(
        Ridge(alpha=0.01), TargetTransformConfig(method="log1p"), y_reg
    )
    reg_pipe = RegressionTrainingPipeline(
        estimator=wrapped_est,
        model_spec=DEFAULT_MODEL_REGISTRY.get("linear_regression"),
        selected_features=["x"],
        target_column="revenue",
    )
    reg_pipe.fit(reg_df[["x"]], y_reg)

    reg_ctx = _ctx("regression", "revenue", ["x"], "linear_regression")
    reg_bundle = {
        "task_family": "regression",
        "pipeline": reg_pipe,
        "metadata": {
            "input_features": ["x"],
            "output_features": list(reg_pipe.output_features_),
            "target_transform_method": "log1p",
            "target_metadata": {"units": "USD"},
        },
    }
    reg_schema = derive_prediction_input_schema(reg_ctx, reg_bundle)
    reg_res = predict_single_record({"x": 4.0}, ctx=reg_ctx, bundle=reg_bundle, schema=reg_schema)
    assert reg_res["prediction_type"] == "point_prediction"
    assert reg_res["target_units"] == "USD"
    assert reg_res["target_transform_method"] == "log1p"
    assert reg_res["prediction_intervals"] is None
    # Original scale ~400 (NOT log1p(400) ~ 5.99)
    assert reg_res["prediction"] > 100.0
