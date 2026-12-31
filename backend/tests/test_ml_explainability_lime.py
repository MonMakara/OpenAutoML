"""Step 12: Unit tests for optional LIME integration."""

import importlib.machinery
from pathlib import Path
import sys
import types

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.exceptions import (
    ExplainabilityConfigError,
    ExplainabilityDependencyError,
)
from app.ml_engine.explainability.lime_explainer import (
    compute_lime_explanation,
    is_lime_available,
)
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore


def _make_ctx(tmp_path: Path):
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "cat": ["a", "a", "b", "b", "a", "b"],
            "y": ["no", "no", "no", "yes", "yes", "yes"],
        }
    )
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=spec,
        selected_features=["x1", "cat"],
        target_column="y",
    )
    pipe.fit(df[["x1", "cat"]], lm.transform(df["y"]))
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
    ctx = build_artifact_context(
        store.load_verified_artifact(
            storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
        )
    )
    return df, ctx


def test_lime_missing_dependency_and_bounds(tmp_path: Path) -> None:
    df, ctx = _make_ctx(tmp_path)
    obs = df.iloc[[5]][["x1", "cat"]]
    bg = df[["x1", "cat"]]

    with pytest.raises(ExplainabilityConfigError, match="num_samples"):
        compute_lime_explanation(ctx, obs, bg, num_samples=10)

    if not is_lime_available():
        with pytest.raises(ExplainabilityDependencyError, match="lime"):
            compute_lime_explanation(ctx, obs, bg)


def test_lime_protocol_with_mocked_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df, ctx = _make_ctx(tmp_path)
    obs = df.iloc[[5]][["x1", "cat"]]
    bg = df[["x1", "cat"]]

    class _FakeExp:
        score = 0.87
        intercept = {1: 0.25}
        local_pred = [0.78]

        def as_list(self, label=1):
            del label
            return [("x1 > 3.50", 0.42), ("cat=b", 0.11)]

    class _FakeTabularExplainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def explain_instance(self, data_row, predict_fn, **kwargs):
            # Exercise the reconstructed DataFrame prediction wrapper
            preds = predict_fn(data_row.reshape(1, -1))
            assert preds.shape == (1, 2)
            return _FakeExp()

    fake_lime_tabular = types.SimpleNamespace(LimeTabularExplainer=_FakeTabularExplainer)
    fake_lime = types.SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec("lime", None),
        lime_tabular=fake_lime_tabular,
    )
    monkeypatch.setitem(sys.modules, "lime", fake_lime)
    monkeypatch.setitem(sys.modules, "lime.lime_tabular", fake_lime_tabular)

    res = compute_lime_explanation(ctx, obs, bg, target_class="yes", num_samples=200)
    assert res["is_local_surrogate"] is True
    assert res["surrogate_fidelity_r2"] == 0.87
    assert res["rules"][0]["rule"] == "x1 > 3.50"
