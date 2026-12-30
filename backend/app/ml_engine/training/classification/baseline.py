"""Baseline classification evaluation using DummyClassifier on identical partitions/metrics."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.training.classification.factory import create_classification_estimator
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.metrics import compute_classification_metrics
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.configuration import (
    BaselineStrategy,
    CandidateModelConfig,
    ResolvedCandidateConfig,
    validate_candidate_config,
)

BASELINE_EXPLANATION = (
    "Baseline classifiers (DummyClassifier) predict strictly from class frequencies without "
    "using input features. A complex model with high accuracy is not automatically useful if "
    "it fails to outperform the baseline under the same validation split and metric."
)

BASELINE_STRATEGIES_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "most_frequent",
        "label": "Most Frequent Class",
        "description": "Always predicts the majority class observed in the training fold.",
    },
    {
        "id": "prior",
        "label": "Prior Class Distribution",
        "description": "Predicts class probabilities matching training class frequencies.",
    },
    {
        "id": "stratified",
        "label": "Stratified Random",
        "description": "Generates random predictions preserving the training class distribution.",
    },
    {
        "id": "uniform",
        "label": "Uniform Random",
        "description": "Predicts every class with equal probability regardless of training priors.",
    },
)


def build_baseline_candidate(
    *,
    problem_type: str,
    strategy: BaselineStrategy = "most_frequent",
    random_state: int = 42,
) -> ResolvedCandidateConfig:
    """Create a validated baseline DummyClassifier candidate configuration."""
    return validate_candidate_config(
        CandidateModelConfig(
            model_id="dummy_classifier",
            label=f"Baseline ({strategy})",
            hyperparameters={"strategy": strategy},
            random_state=random_state,
        ),
        problem_type=problem_type,
        default_random_state=random_state,
    )


def evaluate_baseline_on_partition(
    X_train: pd.DataFrame,
    y_train_encoded: np.ndarray,
    X_val: pd.DataFrame,
    y_val_encoded: np.ndarray,
    *,
    label_manager: TargetLabelManager,
    selected_features: list[str],
    target_column: str,
    strategy: BaselineStrategy = "most_frequent",
    averaging: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate a baseline DummyClassifier on identical train/val partitions and metrics."""
    candidate = build_baseline_candidate(
        problem_type=label_manager.problem_type,
        strategy=strategy,
        random_state=random_state,
    )
    spec = DEFAULT_MODEL_REGISTRY.get("dummy_classifier")
    built = create_classification_estimator(candidate, deterministic_mode=True)
    pipe = ClassificationTrainingPipeline(
        estimator=built.estimator,
        model_spec=spec,
        selected_features=selected_features,
        target_column=target_column,
        preprocessing_config=None,
    ).fit(X_train, y_train_encoded)

    y_pred = pipe.predict(X_val)
    raw_proba = pipe.predict_proba(X_val)
    aligned_proba = (
        label_manager.align_probabilities(raw_proba, built.estimator.classes_)
        if raw_proba is not None
        else None
    )
    metrics = compute_classification_metrics(
        y_val_encoded,
        y_pred,
        label_manager=label_manager,
        y_proba=aligned_proba,
        averaging=averaging,
    )
    return {
        "model_id": "dummy_classifier",
        "label": candidate.label,
        "strategy": strategy,
        "is_baseline": True,
        "explanation": BASELINE_EXPLANATION,
        "metrics": metrics,
    }
