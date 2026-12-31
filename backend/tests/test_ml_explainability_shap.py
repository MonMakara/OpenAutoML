"""Step 9: Unit tests for optional SHAP integration and strategy selection."""

import importlib.machinery
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.common import ExplanationOutputSpace
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.exceptions import ExplainabilityDependencyError
from app.ml_engine.explainability.shap_explainer import (
    compute_shap_values,
    is_shap_available,
    select_shap_strategy,
)
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def _build_lr_ctx(tmp_path: Path):
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "x2": [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "y": ["no", "no", "no", "no", "yes", "yes", "yes", "yes"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=spec,
        selected_features=["x1", "x2"],
        target_column="y",
    )
    pipe.fit(df[["x1", "x2"]], lm.transform(df["y"]))
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        RefitResult(
            model_id="logistic_regression",
            display_name=spec.display_name,
            label=spec.display_name,
            fitted_pipeline=pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=pipe.input_features_,
            output_features=pipe.output_features_,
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
    ctx = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
        )
    )
    manifest = {
        "train_indices": [0, 1, 2, 3, 4, 5],
        "validation_indices": [6, 7],
        "test_indices": [],
    }
    return ctx, select_explanation_data(df, ctx, manifest)


def test_shap_strategy_selection_and_missing_dependency_handling(tmp_path: Path) -> None:
    ctx_lr, sel_lr = _build_lr_ctx(tmp_path)
    assert select_shap_strategy(ctx_lr) == "linear_explainer"

    if not is_shap_available():
        with pytest.raises(ExplainabilityDependencyError, match="shap"):
            compute_shap_values(ctx_lr, sel_lr)

    # Check RF strategy
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0], "y": ["a", "a", "b", "b"]})
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    rf_spec = DEFAULT_MODEL_REGISTRY.get("random_forest_classifier")
    rf_pipe = ClassificationTrainingPipeline(
        estimator=RandomForestClassifier(n_estimators=5, random_state=42),
        model_spec=rf_spec,
        selected_features=["x1"],
        target_column="y",
    )
    rf_pipe.fit(df[["x1"]], lm.transform(df["y"]))
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage_rf"))
    s_rf = store.save_refit_artifact(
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
            refit_row_count=4,
            held_out_test_row_count=0,
            resampling_summary=None,
            fit_duration_seconds=0.01,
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
    assert select_shap_strategy(ctx_rf) == "tree_explainer"


def test_shap_protocol_and_additivity_with_mocked_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx_lr, sel_lr = _build_lr_ctx(tmp_path)

    class _FakeLinearExplainer:
        def __init__(self, estimator, bg):
            self.estimator = estimator
            self.expected_value = float(estimator.intercept_[0]) + float(
                np.dot(np.mean(bg, axis=0), estimator.coef_[0])
            )

        def shap_values(self, X):
            # Exact linear SHAP values satisfying additivity in log-odds space
            dec = self.estimator.decision_function(X)
            total_contrib = dec - self.expected_value
            sv = np.zeros_like(X, dtype=float)
            sv[:, 0] = total_contrib
            return sv

    fake_shap = types.SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec("shap", None),
        LinearExplainer=_FakeLinearExplainer,
        TreeExplainer=_FakeLinearExplainer,
        KernelExplainer=_FakeLinearExplainer,
    )
    monkeypatch.setitem(sys.modules, "shap", fake_shap)

    res = compute_shap_values(ctx_lr, sel_lr, target_class="yes")
    assert res["explainer_type"] == "linear_explainer"
    assert res["output_space"] == ExplanationOutputSpace.LOG_ODDS.value
    assert res["additivity_verified"] is True
    assert res["max_additivity_error"] is not None and res["max_additivity_error"] < 1e-6

    # Also check regression Ridge
    df_r = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]})
    r_spec = DEFAULT_MODEL_REGISTRY.get("ridge_regressor")
    r_pipe = RegressionTrainingPipeline(
        estimator=Ridge(),
        model_spec=r_spec,
        selected_features=["x1"],
        target_column="y",
    )
    r_pipe.fit(df_r[["x1"]], df_r["y"].to_numpy())
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage_r"))
    s_r = store.save_refit_artifact(
        RegressionRefitResult(
            model_id="ridge_regressor",
            display_name=r_spec.display_name,
            label=r_spec.display_name,
            fitted_pipeline=r_pipe,
            input_features=r_pipe.input_features_,
            output_features=r_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=5,
            held_out_test_row_count=0,
            fit_duration_seconds=0.01,
            target_metadata={"target_column": "y"},
            target_transform_method="none",
        ),
        training_run_id="r3",
        candidate_id="c3",
        experiment_id="e3",
        dataset_id="d3",
        dataset_checksum="chk3",
        split_id="s3",
    )
    ctx_r = build_artifact_context(
        store.load_verified_artifact(
            storage_key=s_r.storage_key, expected_sha256=s_r.sha256_checksum
        )
    )
    sel_r = select_explanation_data(
        df_r, ctx_r, {"train_indices": [0, 1, 2], "validation_indices": [3, 4], "test_indices": []}
    )

    class _FakeRegExplainer:
        def __init__(self, estimator, bg):
            self.estimator = estimator
            self.expected_value = float(np.mean(estimator.predict(bg)))

        def shap_values(self, X):
            return (self.estimator.predict(X) - self.expected_value).reshape(-1, 1)

    monkeypatch.setitem(
        sys.modules,
        "shap",
        types.SimpleNamespace(
            __spec__=importlib.machinery.ModuleSpec("shap", None),
            LinearExplainer=_FakeRegExplainer,
        ),
    )
    res_r = compute_shap_values(ctx_r, sel_r)
    assert res_r["output_space"] == ExplanationOutputSpace.RAW_PREDICTION.value
    assert res_r["additivity_verified"] is True
