"""Step 10: Unit tests for global SHAP summaries, beeswarm, and dependence."""

import importlib.machinery
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.shap_global import compute_global_shap_summary
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore


def test_global_shap_summary_beeswarm_and_dependence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "x2": [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "y": ["a", "a", "a", "a", "b", "b", "b", "b"],
        }
    )
    lm = TargetLabelManager(
        problem_type="multiclass_classification" if False else "binary_classification"
    ).fit(df["y"])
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
    sel = select_explanation_data(
        df,
        ctx,
        {"train_indices": [0, 1, 2, 3, 4, 5], "validation_indices": [6, 7], "test_indices": []},
    )

    class _FakeLinearExplainer:
        def __init__(self, estimator, bg):
            self.estimator = estimator
            self.expected_value = float(estimator.intercept_[0]) + float(
                np.dot(np.mean(bg, axis=0), estimator.coef_[0])
            )

        def shap_values(self, X):
            dec = self.estimator.decision_function(X)
            sv = np.zeros_like(X, dtype=float)
            sv[:, 0] = dec - self.expected_value
            return sv

    monkeypatch.setitem(
        sys.modules,
        "shap",
        types.SimpleNamespace(
            __spec__=importlib.machinery.ModuleSpec("shap", None),
            LinearExplainer=_FakeLinearExplainer,
        ),
    )

    summary = compute_global_shap_summary(ctx, sel, target_class="b", dependence_feature="x1")
    assert summary["target_class"] == "b"
    assert summary["additivity_verified"] is True
    assert len(summary["transformed_importance"]) == 2
    assert len(summary["beeswarm"]) == 2
    assert summary["dependence"] is not None
    assert len(summary["dependence"]["points"]) == 2
