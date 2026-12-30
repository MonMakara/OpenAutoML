"""Tests for Milestone 7 Step 14: basic validation residual diagnostics & chart payloads."""

import json

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
)
from app.ml_engine.training.common import TrainingProfile
from app.ml_engine.training.configuration import CandidateModelConfig, TrainingRunConfig
from app.ml_engine.training.regression.diagnostics import (
    compute_cv_oof_diagnostics,
    compute_regression_diagnostics,
)
from app.ml_engine.training.runner import execute_regression_training_run


def test_diagnostics_exact_residuals_sampling_and_constant_histogram() -> None:
    # Exact small array
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([9.0, 22.0, 30.0, 37.0])
    diag = compute_regression_diagnostics(y_true, y_pred, evaluation_source="validation_partition")
    assert diag["available"] is True
    assert diag["residual_definition"] == "actual - predicted"
    # Residuals are [1, -2, 0, 3] -> mean = 0.5, min = -2, max = 3
    assert diag["residual_summary"]["count"] == 4
    assert diag["residual_summary"]["mean"] == 0.5
    assert diag["residual_summary"]["min"] == -2.0
    assert diag["residual_summary"]["max"] == 3.0
    assert diag["sampled"] is False
    assert len(diag["actual_vs_predicted"]) == 4
    assert len(diag["residual_vs_predicted"]) == 4
    assert len(diag["residual_histogram"]) >= 4

    # Large array triggers deterministic sampling cap
    rng = np.random.default_rng(1)
    big_t = rng.normal(50.0, 10.0, 1200)
    big_p = big_t + rng.normal(0.0, 1.5, 1200)
    big_diag = compute_regression_diagnostics(
        big_t, big_p, evaluation_source="cross_validation", max_scatter_points=300
    )
    assert big_diag["original_observation_count"] == 1200
    assert big_diag["displayed_observation_count"] == 300
    assert big_diag["sampled"] is True
    assert len(big_diag["actual_vs_predicted"]) == 300

    # Zero-residual constant case stays valid
    zero_diag = compute_regression_diagnostics(
        np.array([5.0, 6.0, 7.0]),
        np.array([5.0, 6.0, 7.0]),
        evaluation_source="validation_partition",
    )
    assert zero_diag["residual_summary"]["std"] == 0.0
    assert len(zero_diag["residual_histogram"]) == 1
    assert zero_diag["residual_histogram"][0]["count"] == 3


def test_cv_oof_diagnostics_aggregates_repeated_kfold_without_double_counting() -> None:
    oof_folds = [
        {
            "fold_index": 0,
            "val_row_ids": [0, 1],
            "y_true": np.array([10.0, 20.0]),
            "y_pred": np.array([11.0, 19.0]),
        },
        {
            "fold_index": 1,
            "val_row_ids": [0, 1],
            "y_true": np.array([10.0, 20.0]),
            "y_pred": np.array([9.0, 21.0]),
        },
    ]
    diag = compute_cv_oof_diagnostics(oof_folds, cv_strategy="repeated_kfold")
    assert diag is not None
    assert diag["is_repeated_cv"] is True
    assert diag["repeat_handling_note"] is not None
    # Unique observations = 2 (NOT 4!) and averaged preds = [10.0, 20.0] -> 0 residuals
    assert diag["original_observation_count"] == 2
    assert diag["residual_summary"]["mean"] == 0.0


def test_regression_runner_attaches_json_safe_diagnostics() -> None:
    rng = np.random.default_rng(21)
    n = 75
    x = rng.uniform(0.0, 10.0, n)
    y = 2.0 * x + 3.0 + rng.normal(0.0, 0.5, n)
    df = pd.DataFrame({"x": x, "y": y})
    manifest = {
        "train_indices": list(range(0, 60)),
        "validation_indices": [],
        "test_indices": list(range(60, 75)),
    }
    exp = ExperimentConfig(
        name="Diag Runner",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )
    run_cfg = TrainingRunConfig(
        name="Diag Run",
        profile=TrainingProfile.CUSTOM,
        include_baseline=True,
        baseline_strategy="mean",
        candidates=[CandidateModelConfig(model_id="linear_regression")],
    )
    res = execute_regression_training_run(
        df, experiment_config=exp, split_manifest=manifest, run_config=run_cfg
    )
    # Entire output must be strictly JSON-serializable without NaN/Inf
    serialized = json.dumps(res, allow_nan=False)
    assert "actual_vs_predicted" in serialized
    for cand in res["candidates"]:
        assert "_oof_folds" not in cand
        assert "_holdout_predictions" not in cand
        assert cand["diagnostics"]["available"] is True
        assert cand["diagnostics"]["original_observation_count"] == 60
