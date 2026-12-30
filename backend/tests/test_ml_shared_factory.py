"""Step 4 tests: Unified shared model factory for all 14 core regressors + cross-task guards."""

import numpy as np
import pytest

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.ml_engine.training.exceptions import TrainingConfigError
from app.ml_engine.training.factory import create_estimator


def test_shared_factory_instantiates_and_fits_all_14_core_regressors() -> None:
    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, size=(80, 4))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 5.0 + rng.normal(0.0, 0.2, size=80)

    core_regs = [
        s for s in DEFAULT_MODEL_REGISTRY.list_models(task_family="regression") if not s.is_optional
    ]
    assert len(core_regs) == 14

    for spec in core_regs:
        cand = validate_candidate_config(
            CandidateModelConfig(model_id=spec.id),
            problem_type="regression",
            default_random_state=42,
        )
        built = create_estimator(cand, problem_type="regression", max_cpu_workers=2)
        built.estimator.fit(X, y)
        preds = built.estimator.predict(X[:5])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


def test_shared_factory_enforces_strict_task_type_dispatch() -> None:
    cls_cand = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="binary_classification",
    )
    with pytest.raises(TrainingConfigError, match="incompatible with problem type"):
        create_estimator(cls_cand, problem_type="regression")

    reg_cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor"),
        problem_type="regression",
    )
    with pytest.raises(TrainingConfigError, match="incompatible with problem type"):
        create_estimator(reg_cand, problem_type="binary_classification")
