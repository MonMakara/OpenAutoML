"""Step 2 tests: Extensible classification algorithm registry."""

import pytest

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.exceptions import ModelNotFoundError

CORE_IDS = {
    "dummy_classifier",
    "logistic_regression",
    "knn_classifier",
    "gaussian_nb",
    "decision_tree_classifier",
    "random_forest_classifier",
    "extra_trees_classifier",
    "svc",
    "adaboost_classifier",
    "gradient_boosting_classifier",
    "hist_gradient_boosting_classifier",
}
OPTIONAL_IDS = {"xgb_classifier", "lgbm_classifier", "catboost_classifier"}


def test_registry_contains_all_core_and_optional_classification_models() -> None:
    models = DEFAULT_MODEL_REGISTRY.list_models(task_family="classification")
    ids = {m.id for m in models}
    assert CORE_IDS.issubset(ids)
    assert OPTIONAL_IDS.issubset(ids)

    for cid in CORE_IDS:
        spec = DEFAULT_MODEL_REGISTRY.get(cid)
        assert spec.is_available() is True
        assert spec.dependency_note() is None
        payload = spec.to_dict()
        assert payload["id"] == cid
        assert isinstance(payload["default_hyperparameters"], dict)
        assert len(payload["supported_problem_types"]) == 2

    for oid in OPTIONAL_IDS:
        spec = DEFAULT_MODEL_REGISTRY.get(oid)
        assert spec.is_optional is True
        payload = spec.to_dict()
        if not spec.is_available():
            assert payload["available"] is False
            assert payload["optional_package"] in (payload["dependency_note"] or "")


def test_registry_profiles_and_unknown_model_rejection() -> None:
    fast_ids = DEFAULT_MODEL_REGISTRY.list_profile_model_ids("fast")
    balanced_ids = DEFAULT_MODEL_REGISTRY.list_profile_model_ids("balanced")
    thorough_ids = DEFAULT_MODEL_REGISTRY.list_profile_model_ids("thorough")

    assert "dummy_classifier" in fast_ids
    assert "logistic_regression" in fast_ids
    assert len(fast_ids) < len(balanced_ids) < len(thorough_ids)

    with pytest.raises(ModelNotFoundError):
        DEFAULT_MODEL_REGISTRY.get("arbitrary_evil_classifier")
