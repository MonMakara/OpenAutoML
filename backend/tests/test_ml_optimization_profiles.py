"""Step 12 tests: Configurable optimization profiles (fast, balanced, thorough, custom)."""

from app.ml_engine.optimization.common import OptimizationProfile
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.profiles import (
    list_optimization_profiles,
    resolve_config_with_profile,
)


def test_optimization_profiles_resolve_task_aware_models_without_overwriting_custom() -> None:
    cls_profiles = list_optimization_profiles(task_family="classification")
    reg_profiles = list_optimization_profiles(task_family="regression")
    assert len(cls_profiles) == 4
    assert len(reg_profiles) == 4

    fast_cls = resolve_config_with_profile(
        OptimizationRunConfig(name="Fast Cls", profile=OptimizationProfile.FAST),
        problem_type="binary_classification",
    )
    assert "logistic_regression" in fast_cls.model_ids
    assert fast_cls.max_trials_per_model == 8

    bal_reg = resolve_config_with_profile(
        OptimizationRunConfig(name="Bal Reg", profile=OptimizationProfile.BALANCED),
        problem_type="regression",
    )
    assert "ridge_regressor" in bal_reg.model_ids
    assert bal_reg.pruning.enabled is True

    # Explicit user model_ids are never silently overwritten
    custom_keep = resolve_config_with_profile(
        OptimizationRunConfig(
            name="Explicit",
            profile=OptimizationProfile.FAST,
            model_ids=["svr"],
            max_trials=12,
        ),
        problem_type="regression",
    )
    assert custom_keep.model_ids == ["svr"]
    assert custom_keep.max_trials == 12
