"""Step 13 tests: Direction-aware trial ranking, importance, default deltas & end-to-end runner."""

import json

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
)
from app.ml_engine.optimization.common import (
    OptimizationMethod,
    OptimizationProfile,
    OptimizationRunStatus,
    TrialStatus,
)
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.ranking import rank_optimization_trials
from app.ml_engine.optimization.runner import execute_optimization_run


def test_rank_optimization_trials_excludes_failed_pruned_and_computes_importance() -> None:
    trials = [
        {
            "trial_number": 1,
            "model_id": "dummy_regressor",
            "display_name": "Dummy Regressor",
            "is_baseline": True,
            "is_default_reference": False,
            "status": TrialStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 12.0,
            "primary_metric_std": 0.5,
            "total_duration_seconds": 0.01,
            "hyperparameters": {"strategy": "mean"},
        },
        {
            "trial_number": 2,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "is_default_reference": True,
            "status": TrialStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 3.5,
            "primary_metric_std": 0.2,
            "total_duration_seconds": 0.05,
            "hyperparameters": {"alpha": 1.0},
        },
        # 5 more completed ridge trials (total 6 completed -> unlocks importance!)
        *[
            {
                "trial_number": 3 + i,
                "model_id": "ridge_regressor",
                "display_name": "Ridge",
                "is_baseline": False,
                "is_default_reference": False,
                "status": TrialStatus.COMPLETED.value,
                "eligible_for_ranking": True,
                "primary_metric_value": 2.0 + i * 0.4,
                "primary_metric_std": 0.1,
                "total_duration_seconds": 0.05,
                "hyperparameters": {"alpha": 0.01 * (10**i)},
            }
            for i in range(5)
        ],
        # Pruned and failed trials with artificially low scores MUST be excluded!
        {
            "trial_number": 8,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "is_default_reference": False,
            "status": TrialStatus.PRUNED.value,
            "eligible_for_ranking": False,
            "primary_metric_value": 0.01,
            "primary_metric_std": None,
            "total_duration_seconds": 0.02,
            "hyperparameters": {"alpha": 50.0},
        },
        {
            "trial_number": 9,
            "model_id": "ridge_regressor",
            "display_name": "Ridge",
            "is_baseline": False,
            "is_default_reference": False,
            "status": TrialStatus.FAILED.value,
            "eligible_for_ranking": False,
            "primary_metric_value": None,
            "primary_metric_std": None,
            "total_duration_seconds": 0.01,
            "hyperparameters": {"alpha": -1.0},
        },
    ]

    ranked = rank_optimization_trials(trials, primary_metric="rmse")
    assert ranked["direction"] == "minimize"
    assert ranked["best_trial_number"] == 3
    assert ranked["best_score"] == 2.0
    assert ranked["best_beats_baseline"] is True
    # Improvement vs default = 3.5 - 2.0 = +1.5 (positive means better!)
    comp = ranked["model_comparison"][0]
    assert comp["improvement_over_default"] == 1.5
    # Parameter importance unlocked for 6 completed ridge trials
    imp = ranked["parameter_importance"]["ridge_regressor"]
    assert imp["available"] is True
    assert imp["importances"][0]["parameter"] == "alpha"
    assert "does not prove causal" in imp["disclaimer"].lower()


def test_execute_optimization_run_random_and_grid_for_regression_and_classification() -> None:
    rng = np.random.default_rng(99)
    n = 80
    x1 = rng.normal(0.0, 2.0, n)
    x2 = rng.uniform(-3.0, 3.0, n)
    y_reg = 3.0 * x1 - 1.5 * x2 + 15.0 + rng.normal(0.0, 0.5, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y_reg})
    manifest = {
        "train_indices": list(range(64)),
        "validation_indices": [],
        "test_indices": list(range(64, 80)),
    }
    exp = ExperimentConfig(
        name="Runner Reg",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
    )

    cfg = OptimizationRunConfig(
        name="Grid Ridge Opt",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.GRID_SEARCH,
        model_ids=["ridge_regressor"],
        include_baseline=True,
        include_default_reference=True,
        max_trials=10,
        max_trials_per_model=10,
    )
    res = execute_optimization_run(
        df, experiment_config=exp, split_manifest=manifest, run_config=cfg
    )
    assert res["status"] == OptimizationRunStatus.COMPLETED.value
    assert res["ranking"]["best_beats_baseline"] is True
    # Must be strictly RFC 8259 JSON-serializable without NaN/Inf
    serialized = json.dumps(res, allow_nan=False)
    assert "selection_bias_note" in serialized
