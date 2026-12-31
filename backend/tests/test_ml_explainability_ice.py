"""Step 14: Unit tests for Individual Conditional Expectation (ICE) analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.exceptions import ExplainabilityCompatibilityError
from app.ml_engine.explainability.ice import compute_ice
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore


def test_ice_standard_and_centered_curves_plus_categorical_rejection(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "x1": np.linspace(-3.0, 3.0, 12),
            "cat": ["a", "b"] * 6,
            "y": ["no"] * 6 + ["yes"] * 6,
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
            refit_row_count=12,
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
        {"train_indices": list(range(8)), "validation_indices": [8, 9, 10, 11], "test_indices": []},
    )

    ice_res = compute_ice(
        ctx, sel, feature="x1", grid_resolution=5, max_curves=3, target_class="yes"
    )
    assert ice_res["sample_size"] == 3
    assert len(ice_res["curves"]) == 3
    assert len(ice_res["pdp_curve"]) == 5

    c_ice = compute_ice(
        ctx, sel, feature="x1", grid_resolution=5, max_curves=3, centered=True, target_class="yes"
    )
    assert c_ice["centered"] is True
    assert all(abs(c["values"][0]) < 1e-6 for c in c_ice["curves"])

    with pytest.raises(ExplainabilityCompatibilityError, match="non-numerical"):
        compute_ice(ctx, sel, feature="cat")
