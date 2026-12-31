"""Step 8: Unit tests for leakage-safe permutation feature importance."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.exceptions import ExplainabilityConfigError
from app.ml_engine.explainability.permutation import compute_permutation_importance
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult, RegressionRefitResult
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def test_permutation_importance_classification_and_regression_directions(tmp_path: Path) -> None:
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))

    # 1. Classification: strong signal vs pure noise
    rng = np.random.default_rng(42)
    n = 40
    sig = np.array([0.0] * 20 + [10.0] * 20)
    noise = rng.normal(0.0, 1.0, size=n)
    df_cls = pd.DataFrame({"sig": sig, "noise": noise, "y": ["no"] * 20 + ["yes"] * 20})
    lm = TargetLabelManager(problem_type="binary_classification").fit(df_cls["y"])
    rf_spec = DEFAULT_MODEL_REGISTRY.get("random_forest_classifier")
    rf_pipe = ClassificationTrainingPipeline(
        estimator=RandomForestClassifier(n_estimators=15, random_state=42),
        model_spec=rf_spec,
        selected_features=["sig", "noise"],
        target_column="y",
    )
    manifest = {
        "train_indices": list(range(0, 12)) + list(range(20, 32)),
        "validation_indices": list(range(12, 18)) + list(range(32, 38)),
        "test_indices": list(range(18, 20)) + list(range(38, 40)),
    }
    train_idx = manifest["train_indices"]
    rf_pipe.fit(df_cls.iloc[train_idx][["sig", "noise"]], lm.transform(df_cls.iloc[train_idx]["y"]))
    stored_cls = store.save_refit_artifact(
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
            refit_row_count=len(train_idx),
            held_out_test_row_count=4,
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
    ctx_cls = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored_cls.storage_key, expected_sha256=stored_cls.sha256_checksum
        )
    )
    sel_cls = select_explanation_data(df_cls, ctx_cls, manifest, explain_partition="validation")
    res_cls = compute_permutation_importance(
        ctx_cls, sel_cls, metric="accuracy", n_repeats=4, random_state=7
    )
    assert res_cls["metric_direction"] == "maximize"
    assert res_cls["evaluation_data_source"]["partition"] == "validation"
    assert res_cls["evaluation_data_source"]["held_out_test_excluded"] is True
    assert res_cls["importances"][0]["feature"] == "sig"
    assert res_cls["importances"][0]["importance_mean"] > 0.2

    # 2. Regression with lower-is-better metric (rmse)
    x_strong = np.linspace(1.0, 20.0, 30)
    x_weak = rng.normal(0.0, 0.01, size=30)
    y_reg = 3.0 * x_strong + 5.0
    df_reg = pd.DataFrame({"x_strong": x_strong, "x_weak": x_weak, "y": y_reg})
    reg_manifest = {
        "train_indices": list(range(0, 20)),
        "validation_indices": list(range(20, 26)),
        "test_indices": list(range(26, 30)),
    }
    ridge_spec = DEFAULT_MODEL_REGISTRY.get("ridge_regressor")
    ridge_pipe = RegressionTrainingPipeline(
        estimator=Ridge(alpha=0.1),
        model_spec=ridge_spec,
        selected_features=["x_strong", "x_weak"],
        target_column="y",
    )
    ridge_pipe.fit(
        df_reg.iloc[reg_manifest["train_indices"]][["x_strong", "x_weak"]],
        df_reg.iloc[reg_manifest["train_indices"]]["y"].to_numpy(),
    )
    stored_reg = store.save_refit_artifact(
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
            refit_row_count=20,
            held_out_test_row_count=4,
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
    ctx_reg = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored_reg.storage_key, expected_sha256=stored_reg.sha256_checksum
        )
    )
    sel_reg = select_explanation_data(df_reg, ctx_reg, reg_manifest, explain_partition="validation")
    res_reg = compute_permutation_importance(
        ctx_reg, sel_reg, metric="rmse", n_repeats=3, random_state=7
    )
    assert res_reg["metric_direction"] == "minimize"
    assert res_reg["importances"][0]["feature"] == "x_strong"
    assert res_reg["importances"][0]["importance_mean"] > 1.0

    with pytest.raises(ExplainabilityConfigError, match="n_repeats"):
        compute_permutation_importance(ctx_reg, sel_reg, n_repeats=999)
