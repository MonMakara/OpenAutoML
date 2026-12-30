"""Baseline regression evaluation using DummyRegressor on identical partitions and metrics."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    RegressionBaselineStrategy,
    ResolvedCandidateConfig,
    validate_candidate_config,
)
from app.ml_engine.training.factory import create_estimator
from app.ml_engine.training.regression.metrics import compute_regression_metrics
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline

REGRESSION_BASELINE_EXPLANATION = (
    "Baseline regressors (DummyRegressor) always predict a constant training target statistic "
    "(mean, median, quantile, or explicit constant) without inspecting features. A candidate "
    "regressor should demonstrate clear improvement over this baseline on both error magnitude "
    "(RMSE/MAE) and R²; a positive R² alone does not automatically guarantee practical usefulness."
)

REGRESSION_BASELINE_STRATEGIES_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "mean",
        "label": "Training Target Mean",
        "description": "Always predicts the arithmetic mean of training targets (minimizes training MSE/RMSE).",
    },
    {
        "id": "median",
        "label": "Training Target Median",
        "description": "Always predicts the median of training targets (minimizes training MAE; robust to outliers).",
    },
    {
        "id": "quantile",
        "label": "Training Target Quantile",
        "description": "Predicts a configurable quantile in [0, 1] of training targets.",
    },
    {
        "id": "constant",
        "label": "Explicit Constant",
        "description": "Predicts a user-specified finite numerical constant.",
    },
)


def build_regression_baseline_candidate(
    *,
    strategy: RegressionBaselineStrategy = "mean",
    quantile: float = 0.5,
    constant: float | None = None,
    random_state: int = 42,
) -> ResolvedCandidateConfig:
    """Create a validated baseline DummyRegressor candidate configuration."""
    hparams: dict[str, Any] = {"strategy": strategy}
    if strategy == "quantile":
        hparams["quantile"] = quantile
    elif strategy == "constant":
        hparams["constant"] = constant
    return validate_candidate_config(
        CandidateModelConfig(
            model_id="dummy_regressor",
            label=f"Baseline ({strategy})",
            hyperparameters=hparams,
            random_state=random_state,
        ),
        problem_type="regression",
        default_random_state=random_state,
    )


def evaluate_regression_baseline_on_partition(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    selected_features: list[str],
    target_column: str,
    strategy: RegressionBaselineStrategy = "mean",
    quantile: float = 0.5,
    constant: float | None = None,
) -> dict[str, Any]:
    """Evaluate a baseline DummyRegressor on identical train/val partitions and metrics."""
    cand = build_regression_baseline_candidate(
        strategy=strategy, quantile=quantile, constant=constant
    )
    spec = DEFAULT_MODEL_REGISTRY.get("dummy_regressor")
    built = create_estimator(cand, problem_type="regression")
    pipe = RegressionTrainingPipeline(
        estimator=built.estimator,
        model_spec=spec,
        selected_features=selected_features,
        target_column=target_column,
        preprocessing_config=None,
    ).fit(X_train, y_train)

    y_pred = pipe.predict(X_val)
    metrics = compute_regression_metrics(y_val, y_pred)
    return {
        "model_id": "dummy_regressor",
        "label": cand.label,
        "strategy": strategy,
        "is_baseline": True,
        "explanation": REGRESSION_BASELINE_EXPLANATION,
        "metrics": metrics,
    }
