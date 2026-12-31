"""Step 4: Unit tests for reproducible, leakage-safe explanation data selection."""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.core.storage import LocalStorageService
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.data_selection import (
    select_explanation_data,
    select_single_observation,
    validate_manual_observation,
)
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityDataError,
)
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.comparison import RefitResult
from app.services.training_artifact_store import TrainingArtifactStore


def _make_ctx(tmp_path: Path) -> tuple[pd.DataFrame, object]:
    df = pd.DataFrame(
        {
            "x1": [float(i) for i in range(30)],
            "x2": [float(i * 2) for i in range(30)],
            "y": ["yes" if i % 2 == 0 else "no" for i in range(30)],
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
            refit_row_count=20,
            held_out_test_row_count=6,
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
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
    )
    return df, build_artifact_context(bundle)


def test_select_explanation_data_reproducible_and_blocks_test_partition(tmp_path: Path) -> None:
    df, ctx = _make_ctx(tmp_path)
    manifest = {
        "train_indices": list(range(0, 18)),
        "validation_indices": list(range(18, 24)),
        "test_indices": list(range(24, 30)),
    }

    sel1 = select_explanation_data(
        df, ctx, manifest, background_sample_size=10, explain_sample_size=4, random_state=7
    )
    sel2 = select_explanation_data(
        df, ctx, manifest, background_sample_size=10, explain_sample_size=4, random_state=7
    )
    assert list(sel1.background_X.index) == list(sel2.background_X.index)
    assert list(sel1.explain_X.index) == list(sel2.explain_X.index)
    assert set(sel1.background_X.index).isdisjoint(set(manifest["test_indices"]))
    assert set(sel1.explain_X.index).isdisjoint(set(manifest["test_indices"]))
    assert sel1.held_out_test_excluded is True

    with pytest.raises(ExplainabilityDataError, match="Held-out test"):
        select_explanation_data(df, ctx, manifest, explain_partition="test")

    with pytest.raises(ExplainabilityDataError, match="held-out test"):
        select_single_observation(df, ctx, manifest, row_index=25)

    obs_df, part = select_single_observation(df, ctx, manifest, row_index=19)
    assert part == "validation"
    assert len(obs_df) == 1


def test_validate_manual_observation_enforces_schema(tmp_path: Path) -> None:
    _, ctx = _make_ctx(tmp_path)
    obs = validate_manual_observation(ctx, {"x1": 1.5, "x2": 3.0})
    assert list(obs.columns) == ["x1", "x2"]

    with pytest.raises(ExplainabilityCompatibilityError, match="Target column"):
        validate_manual_observation(ctx, {"x1": 1.5, "x2": 3.0, "y": "yes"})

    with pytest.raises(ExplainabilityCompatibilityError, match="Missing"):
        validate_manual_observation(ctx, {"x1": 1.5})
