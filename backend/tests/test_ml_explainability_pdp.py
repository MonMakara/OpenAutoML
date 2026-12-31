"""Step 13: Unit tests for Partial Dependence Plot (PDP) analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import select_explanation_data
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityConfigError,
)
from app.ml_engine.explainability.partial_dependence import compute_partial_dependence
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.comparison import RegressionRefitResult
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline
from app.services.training_artifact_store import TrainingArtifactStore


def test_partial_dependence_1d_numeric_categorical_and_2d(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "x1": np.linspace(1.0, 10.0, 12),
            "x2": np.linspace(10.0, 1.0, 12),
            "cat": ["low", "high"] * 6,
            "y": np.linspace(1.0, 10.0, 12) * 2.0 + np.array([0.0, 5.0] * 6),
        }
    )
    spec = DEFAULT_MODEL_REGISTRY.get("ridge_regressor")
    pipe = RegressionTrainingPipeline(
        estimator=Ridge(alpha=0.1),
        model_spec=spec,
        selected_features=["x1", "x2", "cat"],
        target_column="y",
    )
    pipe.fit(df[["x1", "x2", "cat"]], df["y"].to_numpy())
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        RegressionRefitResult(
            model_id="ridge_regressor",
            display_name=spec.display_name,
            label=spec.display_name,
            fitted_pipeline=pipe,
            input_features=pipe.input_features_,
            output_features=pipe.output_features_,
            effective_hyperparameters={},
            applied_adjustments=[],
            warnings=[],
            refit_partitions_used=["train"],
            refit_row_count=12,
            held_out_test_row_count=0,
            fit_duration_seconds=0.01,
            target_metadata={"target_column": "y"},
            target_transform_method="none",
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
        {"train_indices": list(range(10)), "validation_indices": [10, 11], "test_indices": []},
    )

    pdp_num = compute_partial_dependence(ctx, sel, features=["x1"], grid_resolution=5)
    assert pdp_num["kind"] == "1d_numeric"
    assert len(pdp_num["grid_values"]) == 5
    assert pdp_num["average_predictions"][-1] > pdp_num["average_predictions"][0]

    pdp_cat = compute_partial_dependence(ctx, sel, features=["cat"], grid_resolution=5)
    assert pdp_cat["kind"] == "1d_categorical"
    assert set(pdp_cat["grid_values"]) == {"low", "high"}

    pdp_2d = compute_partial_dependence(ctx, sel, features=["x1", "x2"], grid_resolution=4)
    assert pdp_2d["kind"] == "2d_numeric"
    assert len(pdp_2d["average_prediction_matrix"]) == 4

    with pytest.raises(ExplainabilityCompatibilityError, match="not in the model"):
        compute_partial_dependence(ctx, sel, features=["missing_col"])
    with pytest.raises(ExplainabilityConfigError, match="grid_resolution"):
        compute_partial_dependence(ctx, sel, features=["x1"], grid_resolution=200)
