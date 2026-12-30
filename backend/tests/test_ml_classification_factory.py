"""Step 4 tests: Safe allowlisted classification estimator factory."""

import numpy as np
import pytest

from app.ml_engine.training.classification.factory import create_classification_estimator
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.ml_engine.training.exceptions import ModelDependencyError


def test_factory_instantiates_and_fits_all_core_classifiers() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(60, 4))
    y = np.array([i % 2 for i in range(60)])

    core_specs = [
        s
        for s in DEFAULT_MODEL_REGISTRY.list_models(task_family="classification")
        if not s.is_optional
    ]
    assert len(core_specs) == 11

    for spec in core_specs:
        resolved = validate_candidate_config(
            CandidateModelConfig(model_id=spec.id),
            problem_type="binary_classification",
            default_random_state=42,
        )
        built = create_classification_estimator(
            resolved,
            imbalance_strategy="class_weight",
            max_cpu_workers=2,
        )
        built.estimator.fit(X, y)
        preds = built.estimator.predict(X[:5])
        assert len(preds) == 5

        if spec.supports_class_weight and not spec.is_baseline:
            assert built.effective_params["class_weight"] == "balanced"
        elif not spec.supports_class_weight and not spec.is_baseline:
            assert any("does not support class_weight" in w for w in built.warnings)


def test_factory_caps_nested_parallelism_and_handles_missing_optional_dep() -> None:
    rf = validate_candidate_config(
        CandidateModelConfig(model_id="random_forest_classifier"),
        problem_type="binary_classification",
    )
    nested = create_classification_estimator(rf, max_cpu_workers=8, inside_parallel_cv=True)
    assert nested.effective_params["n_jobs"] == 1

    with pytest.raises(ModelDependencyError):
        validate_candidate_config(
            CandidateModelConfig(model_id="lgbm_classifier"),
            problem_type="binary_classification",
        )
