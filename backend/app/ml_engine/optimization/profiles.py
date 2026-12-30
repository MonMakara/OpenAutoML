"""Transparent, beginner-friendly hyperparameter optimization profiles (never mutate experiment CV)."""

from typing import Any

from app.ml_engine.optimization.common import (
    OptimizationMethod,
    OptimizationProfile,
    PruningStrategy,
)
from app.ml_engine.optimization.config import (
    EarlyStoppingConfig,
    OptimizationRunConfig,
    PruningConfig,
)
from app.ml_engine.optimization.optuna_strategy import is_optuna_available
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.common import is_regression_problem
from app.ml_engine.training.registry import ModelRegistry

_PROFILE_MODELS: dict[str, dict[str, tuple[str, ...]]] = {
    "classification": {
        "fast": (
            "logistic_regression",
            "decision_tree_classifier",
            "hist_gradient_boosting_classifier",
        ),
        "balanced": (
            "logistic_regression",
            "random_forest_classifier",
            "extra_trees_classifier",
            "hist_gradient_boosting_classifier",
        ),
        "thorough": (
            "logistic_regression",
            "knn_classifier",
            "random_forest_classifier",
            "extra_trees_classifier",
            "gradient_boosting_classifier",
            "hist_gradient_boosting_classifier",
        ),
    },
    "regression": {
        "fast": (
            "ridge_regressor",
            "decision_tree_regressor",
            "hist_gradient_boosting_regressor",
        ),
        "balanced": (
            "ridge_regressor",
            "elastic_net_regressor",
            "random_forest_regressor",
            "hist_gradient_boosting_regressor",
        ),
        "thorough": (
            "ridge_regressor",
            "lasso_regressor",
            "elastic_net_regressor",
            "random_forest_regressor",
            "extra_trees_regressor",
            "hist_gradient_boosting_regressor",
        ),
    },
}


def list_optimization_profiles(
    *,
    task_family: str = "classification",
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> list[dict[str, Any]]:
    """Return transparent profile presets for UI & API consumers."""
    fam = "regression" if task_family == "regression" else "classification"
    optuna_ok = is_optuna_available()
    adaptive_method = (
        OptimizationMethod.OPTUNA_TPE.value if optuna_ok else OptimizationMethod.RANDOM_SEARCH.value
    )

    def _avail(ids: tuple[str, ...]) -> list[str]:
        return [mid for mid in ids if registry.get(mid).is_available()]

    return [
        {
            "id": OptimizationProfile.FAST.value,
            "label": "Fast",
            "recommended_method": OptimizationMethod.RANDOM_SEARCH.value,
            "model_ids": _avail(_PROFILE_MODELS[fam]["fast"]),
            "max_trials": 24,
            "max_trials_per_model": 8,
            "max_duration_seconds": 120,
            "pruning_enabled": False,
            "early_stopping_enabled": False,
            "recommended_cv_note": "Works best with 3-fold CV (existing experiment CV is preserved unchanged).",
            "description": (
                "Compact selection of 3 fast models using Random Search (up to 8 trials/model). "
                "Designed for quick iteration; does not guarantee a specific runtime or score gain."
            ),
        },
        {
            "id": OptimizationProfile.BALANCED.value,
            "label": "Balanced (Recommended)",
            "recommended_method": adaptive_method,
            "model_ids": _avail(_PROFILE_MODELS[fam]["balanced"]),
            "max_trials": 45,
            "max_trials_per_model": 15,
            "max_duration_seconds": 300,
            "pruning_enabled": True,
            "early_stopping_enabled": False,
            "recommended_cv_note": "Works well with 3–5 fold CV (existing experiment CV is preserved unchanged).",
            "description": (
                "Diverse mix of 4 linear, tree, and boosting models using "
                f"{'Optuna TPE' if optuna_ok else 'Random Search'} (up to 15 trials/model) with "
                "optional median fold pruning. Does not silently override experiment splits."
            ),
        },
        {
            "id": OptimizationProfile.THOROUGH.value,
            "label": "Thorough",
            "recommended_method": adaptive_method,
            "model_ids": _avail(_PROFILE_MODELS[fam]["thorough"]),
            "max_trials": 100,
            "max_trials_per_model": 25,
            "max_duration_seconds": 900,
            "pruning_enabled": True,
            "early_stopping_enabled": True,
            "recommended_cv_note": "Intended for 5-fold CV when dataset size permits (experiment CV unchanged).",
            "description": (
                "Broader 6-model search with larger explicitly bounded trial count (up to 25/model), "
                "median fold pruning, and safe inner-split early stopping where compatible."
            ),
        },
        {
            "id": OptimizationProfile.CUSTOM.value,
            "label": "Custom",
            "recommended_method": OptimizationMethod.RANDOM_SEARCH.value,
            "model_ids": [],
            "max_trials": 30,
            "max_trials_per_model": 15,
            "max_duration_seconds": 300,
            "pruning_enabled": False,
            "early_stopping_enabled": False,
            "recommended_cv_note": "Uses your exact experiment validation setup and custom search spaces.",
            "description": (
                "Full manual control over candidate algorithms, search method, custom search spaces, "
                "budgets, pruning, and early stopping."
            ),
        },
    ]


def resolve_config_with_profile(
    config: OptimizationRunConfig,
    *,
    problem_type: str,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> OptimizationRunConfig:
    """Populate default model_ids for non-custom profiles without silently overwriting user choices."""
    if config.profile == OptimizationProfile.CUSTOM or config.model_ids:
        return config

    fam = "regression" if is_regression_problem(problem_type) else "classification"
    profiles = {p["id"]: p for p in list_optimization_profiles(task_family=fam, registry=registry)}
    preset = profiles[config.profile.value]

    updates: dict[str, Any] = {
        "model_ids": list(preset["model_ids"]),
        "max_trials": int(preset["max_trials"]),
        "max_trials_per_model": int(preset["max_trials_per_model"]),
        "max_duration_seconds": int(preset["max_duration_seconds"]),
        "pruning": PruningConfig(
            enabled=bool(preset["pruning_enabled"]),
            strategy=PruningStrategy.MEDIAN if preset["pruning_enabled"] else PruningStrategy.NONE,
        ),
        "early_stopping": EarlyStoppingConfig(enabled=bool(preset["early_stopping_enabled"])),
    }
    return config.model_copy(update=updates)
