"""Step 7 tests: Training-only class imbalance resampling & strict compatibility checks."""

import numpy as np
import pytest

from app.ml_engine.experiments.config import ClassImbalanceConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.imbalance import apply_training_resampling


def test_random_oversampling_undersampling_and_smote_reproducibility() -> None:
    rng = np.random.default_rng(7)
    X_maj = rng.normal(0.0, 1.0, size=(40, 3))
    X_min = rng.normal(3.0, 0.5, size=(10, 3))
    X = np.vstack([X_maj, X_min])
    y = np.array([0] * 40 + [1] * 10)

    # Random oversampling
    Xo1, yo1, meta_o = apply_training_resampling(
        X, y, ClassImbalanceConfig(strategy="random_oversampling"), random_state=42
    )
    Xo2, yo2, _ = apply_training_resampling(
        X, y, ClassImbalanceConfig(strategy="random_oversampling"), random_state=42
    )
    assert np.array_equal(Xo1, Xo2) and np.array_equal(yo1, yo2)
    assert meta_o["class_counts_after"] == {"0": 40, "1": 40}
    assert meta_o["training_only_verified"] is True

    # Random undersampling
    Xu, yu, meta_u = apply_training_resampling(
        X, y, ClassImbalanceConfig(strategy="random_undersampling"), random_state=42
    )
    assert len(yu) == 20
    assert meta_u["class_counts_after"] == {"0": 10, "1": 10}

    # Pure-NumPy/NearestNeighbors SMOTE
    Xs1, ys1, meta_s = apply_training_resampling(
        X,
        y,
        ClassImbalanceConfig(strategy="smote", k_neighbors=3),
        random_state=42,
        has_categorical_features=False,
    )
    Xs2, ys2, _ = apply_training_resampling(
        X,
        y,
        ClassImbalanceConfig(strategy="smote", k_neighbors=3),
        random_state=42,
        has_categorical_features=False,
    )
    assert np.allclose(Xs1, Xs2) and np.array_equal(ys1, ys2)
    assert meta_s["class_counts_after"] == {"0": 40, "1": 40}


def test_smote_rejects_categoricals_and_insufficient_minority_samples() -> None:
    X = np.ones((20, 3), dtype=float)
    y = np.array([0] * 17 + [1] * 3)

    # Never blindly apply SMOTE to categorical/one-hot features.
    with pytest.raises(TrainingCompatibilityError, match="categorical"):
        apply_training_resampling(
            X,
            y,
            ClassImbalanceConfig(strategy="smote", k_neighbors=2),
            has_categorical_features=True,
        )

    # Reject when minority_count <= k_neighbors.
    with pytest.raises(TrainingCompatibilityError, match="k_neighbors"):
        apply_training_resampling(
            X,
            y,
            ClassImbalanceConfig(strategy="smote", k_neighbors=5),
            has_categorical_features=False,
        )
