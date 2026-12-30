"""Step 12 tests: Multi-model classification execution, profiles, failure isolation, cancellation."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
)
from app.ml_engine.training.common import CandidateStatus, TrainingRunStatus
from app.ml_engine.training.configuration import CandidateModelConfig, TrainingRunConfig
from app.ml_engine.training.runner import execute_classification_training_run


def _make_cls_df(n: int = 80) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(55)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y = ((x1 + 0.5 * x2) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    manifest = {
        "train_indices": list(range(0, 64)),
        "validation_indices": [],
        "test_indices": list(range(64, n)),
    }
    return df, manifest


def test_multi_model_fast_profile_runs_baseline_and_candidates() -> None:
    df, manifest = _make_cls_df(80)
    exp_cfg = ExperimentConfig(
        name="Fast Multi-Model",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1"),
    )
    run_cfg = TrainingRunConfig(name="Fast Run", profile="fast", include_baseline=True)
    result = execute_classification_training_run(
        df, experiment_config=exp_cfg, split_manifest=manifest, run_config=run_cfg
    )
    assert result["status"] == TrainingRunStatus.COMPLETED.value
    assert result["candidates"][0]["is_baseline"] is True
    assert result["completed_candidates"] == result["total_candidates"] >= 3


def test_multi_model_cooperative_cancellation_stops_remaining_candidates() -> None:
    df, manifest = _make_cls_df(80)
    exp_cfg = ExperimentConfig(
        name="Cancel Run",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="accuracy"),
    )
    run_cfg = TrainingRunConfig(
        name="Cancel Test",
        profile="custom",
        include_baseline=False,
        candidates=[
            CandidateModelConfig(model_id="logistic_regression"),
            CandidateModelConfig(model_id="decision_tree_classifier"),
            CandidateModelConfig(
                model_id="random_forest_classifier", hyperparameters={"n_estimators": 20}
            ),
        ],
    )

    events: list[dict] = []
    should_cancel = {"flag": False}

    def _on_prog(ev: dict) -> None:
        events.append(ev)
        if ev.get("candidate_event") == "completed" and ev["current_candidate_index"] == 0:
            should_cancel["flag"] = True

    result = execute_classification_training_run(
        df,
        experiment_config=exp_cfg,
        split_manifest=manifest,
        run_config=run_cfg,
        cancel_check=lambda: should_cancel["flag"],
        progress_callback=_on_prog,
    )
    assert result["status"] == TrainingRunStatus.CANCELLED.value
    assert result["candidates"][0]["status"] == CandidateStatus.COMPLETED.value
    assert result["candidates"][1]["status"] == CandidateStatus.CANCELLED.value
    assert result["candidates"][2]["status"] == CandidateStatus.CANCELLED.value
