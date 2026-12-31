"""Step 28: Machine Learning Reliability & Validation Boundary Audit for XAI."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.common import ExplanationOutputSpace
from app.ml_engine.explainability.data_selection import (
    select_explanation_data,
    select_single_observation,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityDataError,
)
from app.ml_engine.explainability.linear_coefficients import compute_linear_coefficients
from app.ml_engine.explainability.local_explanations import explain_local_prediction
from app.ml_engine.explainability.native_importance import compute_native_importance
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore


def test_xai_does_not_refit_pipeline_or_leak_test_set_or_fabricate_probabilities(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "x1": np.linspace(-4.0, 4.0, 24),
            "x2": np.linspace(4.0, -4.0, 24),
            "y": ["no"] * 12 + ["yes"] * 12,
        }
    )
    df_copy = df.copy(deep=True)
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    lr_spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    lr_pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=lr_spec,
        selected_features=["x1", "x2"],
        target_column="y",
    )
    lr_pipe.fit(df.iloc[:16][["x1", "x2"]], lm.transform(df.iloc[:16]["y"]))
    orig_coef = lr_pipe.estimator.coef_.copy()

    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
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
            refit_row_count=16,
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
    ctx = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
        )
    )
    manifest = {
        "train_indices": list(range(0, 16)),
        "validation_indices": list(range(16, 20)),
        "test_indices": list(range(20, 24)),
    }

    sel = select_explanation_data(df, ctx, manifest)
    assert sel.held_out_test_excluded is True
    assert set(sel.explain_X.index).isdisjoint(set(manifest["test_indices"]))

    with pytest.raises(ExplainabilityDataError):
        select_single_observation(df, ctx, manifest, row_index=21)

    coef_res = compute_linear_coefficients(ctx)
    assert coef_res["output_space"] == ExplanationOutputSpace.LOG_ODDS.value
    assert "causality" in coef_res["non_causal_disclaimer"].lower()
    assert np.allclose(ctx.fitted_estimator.coef_, orig_coef)
    pd.testing.assert_frame_equal(df, df_copy)

    # SVC without probability=True must NOT fabricate probabilities
    svc_spec = DEFAULT_MODEL_REGISTRY.get("svc")
    svc_pipe = ClassificationTrainingPipeline(
        estimator=SVC(kernel="rbf", probability=False),
        model_spec=svc_spec,
        selected_features=["x1", "x2"],
        target_column="y",
    )
    svc_pipe.fit(df.iloc[:16][["x1", "x2"]], lm.transform(df.iloc[:16]["y"]))
    s_svc = store.save_refit_artifact(
        RefitResult(
            model_id="svc",
            display_name=svc_spec.display_name,
            label=svc_spec.display_name,
            fitted_pipeline=svc_pipe,
            label_manager=lm,
            label_mapping=lm.to_dict(),
            input_features=svc_pipe.input_features_,
            output_features=svc_pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=16,
            held_out_test_row_count=4,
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
    ctx_svc = build_artifact_context(
        store.load_verified_artifact(
            storage_key=s_svc.storage_key, expected_sha256=s_svc.sha256_checksum
        )
    )
    local_svc = explain_local_prediction(
        ctx_svc, df.iloc[[17]][["x1", "x2"]], sel.background_X, method="auto"
    )
    assert local_svc["probabilities"] is None
    assert local_svc["output_space"] == ExplanationOutputSpace.DECISION_FUNCTION.value

    with pytest.raises(ExplainabilityCompatibilityError):
        compute_native_importance(ctx_svc)
