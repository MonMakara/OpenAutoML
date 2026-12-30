"""Step 10 tests: Single-candidate regression trainer with target transform & failure handling."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig, SplitConfig
from app.ml_engine.training.common import CandidateStatus, EvaluationSource
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.ml_engine.training.regression.trainer import train_single_regression_candidate


def test_regression_trainer_fits_with_log1p_transform_in_original_units() -> None:
    rng = np.random.default_rng(42)
    n = 80
    x1 = rng.uniform(1.0, 5.0, size=n)
    x2 = rng.uniform(0.0, 3.0, size=n)
    y = np.exp(0.6 * x1 + 0.2 * x2) + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": ["a", "b"] * 40, "price": np.maximum(y, 1.0)})
    df_orig = df.copy(deep=True)
    manifest = {
        "train_indices": list(range(0, 56)),
        "validation_indices": list(range(56, 68)),
        "test_indices": list(range(68, 80)),
    }
    cfg = ExperimentConfig(
        name="Reg Trainer",
        target_column="price",
        problem_type="regression",
        selected_features=["x1", "x2", "cat"],
        split=SplitConfig(
            mode="train_validation_test",
            strategy="random",
            train_size=0.7,
            validation_size=0.15,
            test_size=0.15,
        ),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor"), problem_type="regression"
    )
    out = train_single_regression_candidate(
        df,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log1p"),
        preserve_fitted_pipeline=True,
    )
    assert out.status == CandidateStatus.COMPLETED.value
    assert out.evaluation_source == EvaluationSource.VALIDATION_PARTITION.value
    assert out.primary_metric_value is not None
    assert out.metrics["values"]["r2"] is not None and out.metrics["values"]["r2"] > 0.7
    assert out.fitted_pipeline is not None
    pd.testing.assert_frame_equal(df, df_orig)


def test_regression_trainer_captures_invalid_log_domain_as_structured_failure() -> None:
    df = pd.DataFrame({"x1": np.arange(30, dtype=float), "y": np.linspace(-10.0, 20.0, 30)})
    manifest = {"train_indices": list(range(0, 20)), "validation_indices": list(range(20, 25))}
    cfg = ExperimentConfig(
        name="Neg Log Fail",
        target_column="y",
        problem_type="regression",
        selected_features=["x1"],
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="linear_regression"), problem_type="regression"
    )
    out = train_single_regression_candidate(
        df,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log"),
    )
    assert out.status == CandidateStatus.FAILED.value
    assert out.error_code == "TrainingCompatibilityError"
    assert "strictly positive" in (out.error_message or "").lower()
