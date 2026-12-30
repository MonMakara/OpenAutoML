"""Tests for Milestone 7 Step 13: direction-aware regression ranking & development-only refit."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig, SplitConfig
from app.ml_engine.training.common import CandidateStatus
from app.ml_engine.training.comparison import (
    rank_candidates,
    refit_selected_candidate,
    refit_selected_regression_candidate,
)
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    validate_candidate_config,
)
from app.ml_engine.training.exceptions import TrainingCompatibilityError


def test_rank_candidates_minimizes_rmse_and_maximizes_r2_preserving_negative_r2() -> None:
    rmse_candidates = [
        {
            "model_id": "dummy_regressor",
            "label": "DummyRegressor (mean)",
            "is_baseline": True,
            "status": CandidateStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 10.5,
            "primary_metric_std": 0.4,
            "total_duration_seconds": 0.01,
        },
        {
            "model_id": "ridge_regressor",
            "label": "Ridge",
            "is_baseline": False,
            "status": CandidateStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 2.1,
            "primary_metric_std": 0.2,
            "total_duration_seconds": 0.05,
        },
        {
            "model_id": "random_forest_regressor",
            "label": "RF",
            "is_baseline": False,
            "status": CandidateStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 1.4,
            "primary_metric_std": 0.1,
            "total_duration_seconds": 0.30,
        },
        {
            "model_id": "svr",
            "label": "SVR (failed)",
            "is_baseline": False,
            "status": CandidateStatus.FAILED.value,
            "eligible_for_ranking": False,
            "primary_metric_value": None,
            "primary_metric_std": None,
            "total_duration_seconds": 0.02,
        },
    ]
    ranked_rmse = rank_candidates(rmse_candidates, primary_metric="rmse")
    assert ranked_rmse["direction"] == "minimize"
    assert ranked_rmse["top_eligible_model_id"] == "random_forest_regressor"
    assert ranked_rmse["top_model_beats_baseline"] is True
    assert ranked_rmse["ranked_candidates"][0]["model_id"] == "random_forest_regressor"
    assert ranked_rmse["ranked_candidates"][0]["rank"] == 1
    assert ranked_rmse["ranked_candidates"][-1]["rank"] is None

    # R2 maximize: negative R2 preserved and correctly fails to beat baseline
    r2_candidates = [
        {
            "model_id": "dummy_regressor",
            "label": "Dummy",
            "is_baseline": True,
            "status": CandidateStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": 0.0,
            "primary_metric_std": 0.0,
            "total_duration_seconds": 0.01,
        },
        {
            "model_id": "linear_regression",
            "label": "Poor Linear",
            "is_baseline": False,
            "status": CandidateStatus.COMPLETED.value,
            "eligible_for_ranking": True,
            "primary_metric_value": -0.35,
            "primary_metric_std": 0.1,
            "total_duration_seconds": 0.02,
        },
    ]
    ranked_r2 = rank_candidates(r2_candidates, primary_metric="r2")
    assert ranked_r2["direction"] == "maximize"
    assert ranked_r2["top_overall_index"] == 0
    assert ranked_r2["top_model_beats_baseline"] is False
    poor = next(c for c in ranked_r2["ranked_candidates"] if c["model_id"] == "linear_regression")
    assert poor["primary_metric_value"] == -0.35
    assert poor["rank"] == 2


def test_refit_selected_regression_candidate_excludes_test_and_preserves_units() -> None:
    rng = np.random.default_rng(11)
    n = 80
    x1 = rng.uniform(1.0, 4.0, n)
    x2 = rng.uniform(0.0, 2.0, n)
    y = np.exp(0.5 * x1 + 0.3 * x2) + 2.0 + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

    manifest = {
        "train_indices": list(range(0, 50)),
        "validation_indices": list(range(50, 64)),
        "test_indices": list(range(64, 80)),
    }
    cfg = ExperimentConfig(
        name="Reg Refit",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        split=SplitConfig(
            mode="train_validation_test",
            strategy="random",
            train_size=0.625,
            validation_size=0.175,
            test_size=0.2,
        ),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor"), problem_type="regression"
    )

    refit1 = refit_selected_candidate(
        df,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log1p"),
        include_validation_in_refit=True,
    )
    assert refit1.refit_partitions_used == ["train", "validation"]
    assert refit1.refit_row_count == 64
    assert refit1.held_out_test_row_count == 16
    assert refit1.target_transform_method == "log1p"

    # Perturbing held-out test rows must produce identical refit predictions
    df_corrupt = df.copy(deep=True)
    df_corrupt.loc[64:, "x1"] = 9999.0
    df_corrupt.loc[64:, "y"] = 999999.0
    refit2 = refit_selected_regression_candidate(
        df_corrupt,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log1p"),
        include_validation_in_refit=True,
    )
    probe = pd.DataFrame({"x1": [2.0, 3.0], "x2": [0.5, 1.5]})
    p1 = refit1.fitted_pipeline.predict(probe)
    p2 = refit2.fitted_pipeline.predict(probe)
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)
    # Predictions are in original units (~5 to ~10), not log space
    assert float(p1[0]) > 3.0 and float(p1[1]) > float(p1[0])

    # Overlapping test index in manifest is rejected
    bad_manifest = {
        "train_indices": list(range(0, 65)),
        "validation_indices": [],
        "test_indices": list(range(64, 80)),
    }
    with pytest.raises(TrainingCompatibilityError, match="overlaps held-out test"):
        refit_selected_regression_candidate(
            df,
            experiment_config=cfg,
            split_manifest=bad_manifest,
            candidate=cand,
        )
