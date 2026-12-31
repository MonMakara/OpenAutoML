"""Step 3 tests: Trusted pipeline prediction integration without refitting (AML-090)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.storage import LocalStorageService
from app.ml_engine.evaluation.exceptions import (
    ArtifactValidationError,
    EvaluationCompatibilityError,
)
from app.ml_engine.evaluation.predictions import generate_trusted_predictions
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig, SplitConfig
from app.ml_engine.training.comparison import (
    refit_selected_candidate,
    refit_selected_regression_candidate,
)
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.services.training_artifact_store import TrainingArtifactStore


def test_trusted_predictions_classification_and_regression_original_units(tmp_path: Path) -> None:
    storage = LocalStorageService(tmp_path / "storage")
    store = TrainingArtifactStore(storage)

    # 1. Classification artifact roundtrip + custom threshold + never refits
    rng = np.random.default_rng(42)
    df_cls = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, 60),
            "x2": rng.normal(0, 1, 60),
            "target": np.where(rng.normal(0, 1, 60) > 0, "yes", "no"),
        }
    )
    exp_cls = ExperimentConfig(
        name="Pred Cls",
        target_column="target",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="stratified", test_size=0.2, random_state=42),
        metrics=MetricsConfig(primary_metric="f1", positive_label="yes"),
    )
    manifest = {
        "train_indices": list(range(48)),
        "validation_indices": [],
        "test_indices": list(range(48, 60)),
    }
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression", hyperparameters={}),
        problem_type="binary_classification",
    )
    refit_cls = refit_selected_candidate(
        df_cls, experiment_config=exp_cls, split_manifest=manifest, candidate=cand
    )
    saved_cls = store.save_refit_artifact(
        refit_cls,
        training_run_id="run-1",
        candidate_id="cand-1",
        experiment_id="exp-1",
        dataset_id="ds-1",
        dataset_checksum="sha_cls",
        split_id="sp-1",
    )
    bundle_cls = store.load_verified_artifact(
        storage_key=saved_cls.storage_key,
        expected_sha256=saved_cls.sha256_checksum,
        expected_dataset_checksum="sha_cls",
    )

    out_cls = generate_trusted_predictions(
        bundle_cls,
        df_cls,
        manifest["test_indices"],
        target_column="target",
        problem_type="binary_classification",
        expected_dataset_checksum="sha_cls",
        decision_threshold=0.6,
    )
    assert out_cls.task_family == "classification"
    assert len(out_cls.y_pred) == 12
    assert out_cls.y_proba is not None and out_cls.y_proba.shape == (12, 2)
    assert out_cls.decision_threshold_applied == 0.6
    assert out_cls.positive_label == "yes"

    # Reject mismatched checksum and missing feature column
    with pytest.raises(ArtifactValidationError):
        generate_trusted_predictions(
            bundle_cls,
            df_cls,
            manifest["test_indices"],
            target_column="target",
            problem_type="binary_classification",
            expected_dataset_checksum="wrong_sha",
        )
    with pytest.raises(EvaluationCompatibilityError):
        generate_trusted_predictions(
            bundle_cls,
            df_cls.drop(columns=["x2"]),
            manifest["test_indices"],
            target_column="target",
            problem_type="binary_classification",
            expected_dataset_checksum="sha_cls",
        )

    # 2. Regression artifact with log1p target transform predicts in ORIGINAL target units
    x1 = rng.normal(0, 1, 60)
    x2 = rng.normal(0, 1, 60)
    y_reg = np.exp(3.0 + 0.5 * x1 - 0.2 * x2)
    df_reg = pd.DataFrame({"x1": x1, "x2": x2, "price": y_reg})
    exp_reg = ExperimentConfig(
        name="Pred Reg",
        target_column="price",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="random", test_size=0.2, random_state=42),
        metrics=MetricsConfig(primary_metric="rmse", averaging=None),
    )
    cand_reg = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor", hyperparameters={"alpha": 1.0}),
        problem_type="regression",
    )
    refit_reg = refit_selected_regression_candidate(
        df_reg,
        experiment_config=exp_reg,
        split_manifest=manifest,
        candidate=cand_reg,
        target_transform=TargetTransformConfig(method="log1p"),
    )
    saved_reg = store.save_refit_artifact(
        refit_reg,
        training_run_id="run-2",
        candidate_id="cand-2",
        experiment_id="exp-2",
        dataset_id="ds-2",
        dataset_checksum="sha_reg",
        split_id="sp-2",
    )
    bundle_reg = store.load_verified_artifact(
        storage_key=saved_reg.storage_key,
        expected_sha256=saved_reg.sha256_checksum,
        expected_dataset_checksum="sha_reg",
    )
    out_reg = generate_trusted_predictions(
        bundle_reg,
        df_reg,
        manifest["test_indices"],
        target_column="price",
        problem_type="regression",
        expected_dataset_checksum="sha_reg",
    )
    assert out_reg.task_family == "regression"
    assert out_reg.target_transform_method == "log1p"
    # Original units are exp(3) ~= 20 (NOT log-space ~3.0)
    assert float(np.mean(out_reg.y_pred)) > 10.0
