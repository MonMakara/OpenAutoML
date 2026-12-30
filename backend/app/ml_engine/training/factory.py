"""Unified allowlisted, task-aware estimator factory for classification and regression."""

from dataclasses import dataclass
import os
from typing import Any

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.common import is_classification_problem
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
    """Instantiated supervised estimator paired with effective parameters and advisories."""

    estimator: Any
    effective_params: dict[str, Any]
    warnings: tuple[str, ...]


def _resolve_n_jobs(max_cpu_workers: int, *, inside_parallel_cv: bool = False) -> int:
    if inside_parallel_cv:
        return 1
    host_cpus = os.cpu_count() or 1
    return max(1, min(int(max_cpu_workers), host_cpus, MAX_ESTIMATOR_JOBS))


def _build_dummy_regressor(params: dict[str, Any]) -> Any:
    clean = dict(params)
    strat = clean.get("strategy", "mean")
    if strat != "quantile":
        clean.pop("quantile", None)
    if strat != "constant":
        clean.pop("constant", None)
    return DummyRegressor(**clean)


def _build_optional_xgb_cls(params: dict[str, Any]) -> Any:
    try:
        from xgboost import XGBClassifier  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'xgboost' is not installed.") from exc
    return XGBClassifier(eval_metric="logloss", **params)


def _build_optional_lgbm_cls(params: dict[str, Any]) -> Any:
    try:
        from lightgbm import LGBMClassifier  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'lightgbm' is not installed.") from exc
    return LGBMClassifier(verbose=-1, **params)


def _build_optional_catboost_cls(params: dict[str, Any]) -> Any:
    try:
        from catboost import CatBoostClassifier  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'catboost' is not installed.") from exc
    cb = dict(params)
    if "random_state" in cb:
        cb["random_seed"] = cb.pop("random_state")
    if "n_jobs" in cb:
        cb["thread_count"] = cb.pop("n_jobs")
    return CatBoostClassifier(verbose=0, **cb)


def _build_optional_xgb_reg(params: dict[str, Any]) -> Any:
    try:
        from xgboost import XGBRegressor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'xgboost' is not installed.") from exc
    return XGBRegressor(**params)


def _build_optional_lgbm_reg(params: dict[str, Any]) -> Any:
    try:
        from lightgbm import LGBMRegressor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'lightgbm' is not installed.") from exc
    return LGBMRegressor(verbose=-1, **params)


def _build_optional_catboost_reg(params: dict[str, Any]) -> Any:
    try:
        from catboost import CatBoostRegressor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelDependencyError("Optional dependency 'catboost' is not installed.") from exc
    cb = dict(params)
    if "random_state" in cb:
        cb["random_seed"] = cb.pop("random_state")
    if "n_jobs" in cb:
        cb["thread_count"] = cb.pop("n_jobs")
    return CatBoostRegressor(verbose=0, **cb)


# Strict static allowlist across both supervised task families.
_ESTIMATOR_BUILDERS: dict[str, Any] = {
    # Classification (11 core + 3 optional)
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
    "xgb_classifier": _build_optional_xgb_cls,
    "lgbm_classifier": _build_optional_lgbm_cls,
    "catboost_classifier": _build_optional_catboost_cls,
    # Regression (14 core + 3 optional)
    "dummy_regressor": _build_dummy_regressor,
    "linear_regression": lambda p: LinearRegression(**p),
    "ridge_regressor": lambda p: Ridge(**p),
    "lasso_regressor": lambda p: Lasso(**p),
    "elastic_net_regressor": lambda p: ElasticNet(**p),
    "huber_regressor": lambda p: HuberRegressor(**p),
    "knn_regressor": lambda p: KNeighborsRegressor(**p),
    "decision_tree_regressor": lambda p: DecisionTreeRegressor(**p),
    "random_forest_regressor": lambda p: RandomForestRegressor(**p),
    "extra_trees_regressor": lambda p: ExtraTreesRegressor(**p),
    "svr": lambda p: SVR(**p),
    "adaboost_regressor": lambda p: AdaBoostRegressor(**p),
    "gradient_boosting_regressor": lambda p: GradientBoostingRegressor(**p),
    "hist_gradient_boosting_regressor": lambda p: HistGradientBoostingRegressor(**p),
    "xgb_regressor": _build_optional_xgb_reg,
    "lgbm_regressor": _build_optional_lgbm_reg,
    "catboost_regressor": _build_optional_catboost_reg,
}


def create_estimator(
    candidate: ResolvedCandidateConfig,
    *,
    problem_type: str,
    imbalance_strategy: str = "none",
    max_cpu_workers: int = 1,
    inside_parallel_cv: bool = False,
    deterministic_mode: bool = True,
    early_stopping_overrides: dict[str, Any] | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> BuiltEstimator:
    """Instantiate an allowlisted classification or regression estimator with task checks."""
    spec = registry.get(candidate.model_id)
    if problem_type not in spec.supported_problem_types:
        raise TrainingConfigError(
            f"Model '{spec.id}' (task '{spec.task_family}') is incompatible with problem type "
            f"'{problem_type}'."
        )

    builder = _ESTIMATOR_BUILDERS.get(spec.id)
    if builder is None:
        raise ModelNotFoundError(f"No registered factory builder for model '{spec.id}'.")

    if not spec.is_available():
        raise ModelDependencyError(
            spec.dependency_note() or f"Optional dependency for '{spec.id}' is not installed."
        )

    params = dict(candidate.hyperparameters)
    if early_stopping_overrides:
        allowed_es = {"early_stopping", "validation_fraction", "n_iter_no_change", "tol"}
        for k, v in early_stopping_overrides.items():
            if k not in allowed_es:
                raise TrainingConfigError(f"Unsupported early stopping parameter '{k}'.")
            params[k] = v
    warnings = list(candidate.warnings)

    if spec.supports_random_state and deterministic_mode:
        params["random_state"] = candidate.random_state

    if spec.supports_n_jobs:
        params["n_jobs"] = _resolve_n_jobs(max_cpu_workers, inside_parallel_cv=inside_parallel_cv)

    if is_classification_problem(problem_type):
        if imbalance_strategy == "class_weight" and not spec.is_baseline:
            if spec.supports_class_weight:
                if params.get("class_weight") is None:
                    params["class_weight"] = "balanced"
            else:
                warnings.append(
                    f"Model '{spec.display_name}' does not support class_weight; trained with "
                    "uniform sample weights."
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
