"""Step 7 tests: Optional training-only numerical target transformations & domain checks."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from app.ml_engine.training.configuration import TargetTransformConfig
from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.regression.target_transforms import (
    TARGET_TRANSFORMS_CATALOG,
    wrap_regressor_with_target_transform,
)


def test_all_target_transforms_fit_and_invert_to_original_units() -> None:
    assert len(TARGET_TRANSFORMS_CATALOG) == 6
    rng = np.random.default_rng(12)
    X = rng.uniform(1.0, 4.0, size=(60, 2))
    y_pos = np.exp(0.8 * X[:, 0] + 0.3 * X[:, 1])

    for method in ("none", "log", "log1p", "standard_scale", "yeo_johnson", "box_cox"):
        wrapped, notes = wrap_regressor_with_target_transform(
            Ridge(alpha=0.1),
            TargetTransformConfig(method=method),
            y_pos,
        )
        wrapped.fit(X, y_pos)
        preds = wrapped.predict(X[:10])
        assert np.all(np.isfinite(preds))
        # Predictions MUST be back in original target scale (~exp(1..4)), NOT log scale.
        assert float(np.mean(preds)) > 5.0
        if method != "none":
            assert len(notes) == 1


def test_target_transforms_reject_invalid_domains_without_silent_shift() -> None:
    y_with_zero = np.array([0.0, 5.0, 10.0, 20.0])
    y_with_neg = np.array([-3.0, 0.0, 5.0, 10.0])

    with pytest.raises(TrainingCompatibilityError, match="strictly positive"):
        wrap_regressor_with_target_transform(
            Ridge(), TargetTransformConfig(method="log"), y_with_zero
        )
    with pytest.raises(TrainingCompatibilityError, match="strictly positive"):
        wrap_regressor_with_target_transform(
            Ridge(), TargetTransformConfig(method="box_cox"), y_with_zero
        )
    with pytest.raises(TrainingCompatibilityError, match="non-negative"):
        wrap_regressor_with_target_transform(
            Ridge(), TargetTransformConfig(method="log1p"), y_with_neg
        )

    # Yeo-Johnson and standard_scale handle negative & zero targets cleanly.
    for method in ("yeo_johnson", "standard_scale"):
        wrapped, _ = wrap_regressor_with_target_transform(
            Ridge(), TargetTransformConfig(method=method), y_with_neg
        )
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        wrapped.fit(X, y_with_neg)
        assert np.all(np.isfinite(wrapped.predict(X)))
