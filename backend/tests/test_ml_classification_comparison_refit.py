"""Step 13 tests: Direction-aware candidate comparison and leakage-safe final refit."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig
from app.ml_engine.training.comparison import (
    rank_classification_candidates,
    refit_selected_classification_candidate,
)
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config


def test_rank_candidates_respects_maximize_minimize_and_excludes_failed() -> None:
    cands = [
        {
            "model_id": "dummy_classifier",
            "label": "Baseline",
            "is_baseline": True,
            "status": "completed",
            "eligible_for_ranking": True,
            "primary_metric_value": 0.50,
            "primary_metric_std": 0.01,
            "total_duration_seconds": 0.01,
        },
        {
            "model_id": "logistic_regression",
            "label": "LR",
            "is_baseline": False,
            "status": "completed",
            "eligible_for_ranking": True,
            "primary_metric_value": 0.82,
            "primary_metric_std": 0.03,
            "total_duration_seconds": 0.2,
        },
        {
            "model_id": "random_forest_classifier",
            "label": "RF",
            "is_baseline": False,
            "status": "completed",
            "eligible_for_ranking": True,
            "primary_metric_value": 0.90,
            "primary_metric_std": 0.02,
            "total_duration_seconds": 0.5,
        },
        {
            "model_id": "svc",
            "label": "SVC Failed",
            "is_baseline": False,
            "status": "failed",
            "eligible_for_ranking": False,
            "primary_metric_value": None,
            "total_duration_seconds": 0.1,
        },
    ]

    # Maximize metric (f1): RF > LR > Baseline; failed SVC unranked.
    res_max = rank_classification_candidates(cands, primary_metric="f1")
    assert res_max["direction"] == "maximize"
    assert res_max["top_eligible_model_id"] == "random_forest_classifier"
    assert res_max["top_model_beats_baseline"] is True
    assert res_max["eligible_count"] == 3
    assert res_max["ineligible_count"] == 1
    assert res_max["ranked_candidates"][-1]["rank"] is None

    # Minimize metric (log_loss): lower is better (0.50 baseline < 0.82 LR < 0.90 RF).
    res_min = rank_classification_candidates(cands, primary_metric="log_loss")
    assert res_min["direction"] == "minimize"
    assert res_min["top_eligible_model_id"] == "logistic_regression"
    assert res_min["top_model_beats_baseline"] is False


def test_refit_uses_permitted_development_partitions_only_and_preserves_test() -> None:
    rng = np.random.default_rng(19)
    n = 60
    df = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=n),
            "x2": rng.normal(0.0, 1.0, size=n),
            "y": [int(i % 2) for i in range(n)],
        }
    )
    manifest = {
        "train_indices": list(range(0, 36)),
        "validation_indices": list(range(36, 48)),
        "test_indices": list(range(48, 60)),
    }
    cfg = ExperimentConfig(
        name="Refit Test",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "x2"],
        metrics=MetricsConfig(primary_metric="accuracy"),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="decision_tree_classifier"),
        problem_type="binary_classification",
    )

    refit_train_only = refit_selected_classification_candidate(
        df,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        include_validation_in_refit=False,
    )
    assert refit_train_only.refit_partitions_used == ["train"]
    assert refit_train_only.refit_row_count == 36
    assert refit_train_only.held_out_test_row_count == 12

    refit_train_val = refit_selected_classification_candidate(
        df,
        experiment_config=cfg,
        split_manifest=manifest,
        candidate=cand,
        include_validation_in_refit=True,
    )
    assert refit_train_val.refit_partitions_used == ["train", "validation"]
    assert refit_train_val.refit_row_count == 48
    assert refit_train_val.held_out_test_row_count == 12
