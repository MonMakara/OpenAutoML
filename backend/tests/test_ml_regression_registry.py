"""Step 2 tests: Regression algorithm registry (14 core + 3 optional) in shared ModelRegistry."""

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY

CORE_REG_IDS = {
    "dummy_regressor",
    "linear_regression",
    "ridge_regressor",
    "lasso_regressor",
    "elastic_net_regressor",
    "huber_regressor",
    "knn_regressor",
    "decision_tree_regressor",
    "random_forest_regressor",
    "extra_trees_regressor",
    "svr",
    "adaboost_regressor",
    "gradient_boosting_regressor",
    "hist_gradient_boosting_regressor",
}
OPT_REG_IDS = {"xgb_regressor", "lgbm_regressor", "catboost_regressor"}


def test_shared_registry_contains_all_core_and_optional_regressors_and_isolates_tasks() -> None:
    reg_models = DEFAULT_MODEL_REGISTRY.list_models(task_family="regression")
    cls_models = DEFAULT_MODEL_REGISTRY.list_models(task_family="classification")

    reg_ids = {m.id for m in reg_models}
    cls_ids = {m.id for m in cls_models}
    assert CORE_REG_IDS.issubset(reg_ids)
    assert OPT_REG_IDS.issubset(reg_ids)
    assert not (reg_ids & cls_ids)

    for rid in CORE_REG_IDS:
        spec = DEFAULT_MODEL_REGISTRY.get(rid)
        assert spec.is_available() is True
        assert spec.supported_problem_types == ("regression",)
        d = spec.to_dict()
        assert d["task_family"] == "regression"
        assert "supports_sample_weight" in d

    for oid in OPT_REG_IDS:
        spec = DEFAULT_MODEL_REGISTRY.get(oid)
        assert spec.is_optional is True
        if not spec.is_available():
            assert spec.dependency_note() is not None


def test_regression_profiles_match_transparent_tiers() -> None:
    fast = DEFAULT_MODEL_REGISTRY.list_profile_model_ids("fast", task_family="regression")
    balanced = DEFAULT_MODEL_REGISTRY.list_profile_model_ids("balanced", task_family="regression")
    thorough = DEFAULT_MODEL_REGISTRY.list_profile_model_ids("thorough", task_family="regression")

    assert set(fast) == {
        "dummy_regressor",
        "linear_regression",
        "ridge_regressor",
        "decision_tree_regressor",
    }
    assert set(fast).issubset(set(balanced))
    assert set(balanced).issubset(set(thorough))
    assert len(thorough) == 14
