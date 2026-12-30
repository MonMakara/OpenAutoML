"""Allowlisted, reproducible classification estimator factory."""

from dataclasses import dataclass
import os
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.configuration import ResolvedCandidateConfig
from app.ml_engine.training.exceptions import (
    ModelDependencyError,
    ModelNotFoundError,
    TrainingConfigError,
)
from app.ml_engine.training.registry import ModelRegistry

MAX_ESTIMATOR_JOBS = 4


@dataclass(frozen=True)
class BuiltEstimator:
    """Instantiated classifier paired with its resolved parameters and advisories."""

    estimator: Any
    effective_params: dict[str, Any]
    warnings: tuple[str, ...]


def _resolve_n_jobs(max_cpu_workers: int, *, inside_parallel_cv: bool = False) -> int:
    """Prevent uncontrolled nested parallelism inside CV or multi-worker training."""
    if inside_parallel_cv:
        return 1
    host_cpus = os.cpu_count() or 1
    return max(1, min(int(max_cpu_workers), host_cpus, MAX_ESTIMATOR_JOBS))


def _build_optional_xgb(params: dict[str, Any]) -> Any:
    try:
        from xgboost import XGBClassifier  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'xgboost' is not installed.") from exc
    return XGBClassifier(eval_metric="logloss", **params)


def _build_optional_lgbm(params: dict[str, Any]) -> Any:
    try:
        from lightgbm import LGBMClassifier  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'lightgbm' is not installed.") from exc
    return LGBMClassifier(verbose=-1, **params)


def _build_optional_catboost(params: dict[str, Any]) -> Any:
    try:
        from catboost import CatBoostClassifier  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'catboost' is not installed.") from exc
    cb_params = dict(params)
    if "random_state" in cb_params:
        cb_params["random_seed"] = cb_params.pop("random_state")
    if "n_jobs" in cb_params:
        cb_params["thread_count"] = cb_params.pop("n_jobs")
    return CatBoostClassifier(verbose=0, **cb_params)


# Strict static allowlist: user-supplied class paths can never be instantiated.
_ESTIMATOR_BUILDERS: dict[str, Any] = {
    "dummy_classifier": lambda p: DummyClassifier(**p),
    "logistic_regression": lambda p: LogisticRegression(**p),
    "knn_classifier": lambda p: KNeighborsClassifier(**p),
    "gaussian_nb": lambda p: GaussianNB(**p),
    "decision_tree_classifier": lambda p: DecisionTreeClassifier(**p),
    "random_forest_classifier": lambda p: RandomForestClassifier(**p),
    "extra_trees_classifier": lambda p: ExtraTreesClassifier(**p),
    "svc": lambda p: SVC(**p),
    "adaboost_classifier": lambda p: AdaBoostClassifier(**p),
    "gradient_boosting_classifier": lambda p: GradientBoostingClassifier(**p),
    "hist_gradient_boosting_classifier": lambda p: HistGradientBoostingClassifier(**p),
    "xgb_classifier": _build_optional_xgb,
    "lgbm_classifier": _build_optional_lgbm,
    "catboost_classifier": _build_optional_catboost,
}


def create_classification_estimator(
    candidate: ResolvedCandidateConfig,
    *,
    imbalance_strategy: str = "none",
    max_cpu_workers: int = 1,
    inside_parallel_cv: bool = False,
    deterministic_mode: bool = True,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> BuiltEstimator:
    """Instantiate an allowlisted classification estimator from validated settings."""
    spec = registry.get(candidate.model_id)
    builder = _ESTIMATOR_BUILDERS.get(spec.id)
    if builder is None:
        raise ModelNotFoundError(f"No registered factory builder for model '{spec.id}'.")

    if not spec.is_available():
        raise ModelDependencyError(
            spec.dependency_note() or f"Optional dependency for '{spec.id}' is not installed."
        )

    params = dict(candidate.hyperparameters)
    warnings = list(candidate.warnings)

    if spec.supports_random_state and deterministic_mode:
        params["random_state"] = candidate.random_state

    if spec.supports_n_jobs:
        params["n_jobs"] = _resolve_n_jobs(max_cpu_workers, inside_parallel_cv=inside_parallel_cv)

    if imbalance_strategy == "class_weight" and not spec.is_baseline:
        if spec.supports_class_weight:
            if params.get("class_weight") is None:
                params["class_weight"] = "balanced"
        else:
            warnings.append(
                f"Model '{spec.display_name}' does not support class_weight; trained with uniform "
                "sample weights."
            )

    try:
        estimator = builder(params)
    except ModelDependencyError:
        raise
    except Exception as exc:
        raise TrainingConfigError(
            f"Failed to construct estimator '{spec.id}' with validated parameters: {exc}"
        ) from exc

    return BuiltEstimator(
        estimator=estimator,
        effective_params=params,
        warnings=tuple(warnings),
    )
