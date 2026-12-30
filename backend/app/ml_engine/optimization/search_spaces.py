"""Authoritative, validated hyperparameter search space registry for all supervised models."""

from dataclasses import asdict, dataclass
import math
from typing import Any

from app.ml_engine.optimization.exceptions import SearchSpaceError
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.exceptions import ModelDependencyError
from app.ml_engine.training.registry import HyperparameterSpec, ModelRegistry, ModelSpec

VALID_DISTRIBUTIONS = frozenset({"linear", "log", "categorical", "discrete"})


@dataclass(frozen=True)
class SearchParamSpec:
    """Declarative search-space specification for one allowlisted model hyperparameter."""

    name: str
    param_type: str  # "int" | "float" | "bool" | "choice" | "discrete" | "int_or_none"
    distribution: str  # "linear" | "log" | "categorical" | "discrete"
    default: Any
    description: str
    low: int | float | None = None
    high: int | float | None = None
    step: int | float | None = None
    choices: tuple[Any, ...] = ()
    grid_values: tuple[Any, ...] = ()
    nullable: bool = False
    enabled_by_default: bool = True
    conditional_on: str | None = None
    conditional_values: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["choices"] = list(self.choices)
        data["grid_values"] = list(self.grid_values)
        data["conditional_values"] = list(self.conditional_values)
        return data


@dataclass(frozen=True)
class ModelSearchSpace:
    """Validated search space definition for a registered algorithm."""

    model_id: str
    display_name: str
    task_family: str
    available: bool
    dependency_note: str | None
    params: tuple[SearchParamSpec, ...]
    conditional_notes: tuple[str, ...] = ()

    def enabled_params(self) -> tuple[SearchParamSpec, ...]:
        return tuple(p for p in self.params if p.enabled_by_default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "task_family": self.task_family,
            "available": self.available,
            "dependency_note": self.dependency_note,
            "params": [p.to_dict() for p in self.params],
            "conditional_notes": list(self.conditional_notes),
            "default_grid_combinations": count_grid_combinations(self),
        }


# Declarative, registry-backed default search spaces for every non-baseline model.
_RAW_SEARCH_SPACE_DEFS: dict[str, dict[str, Any]] = {
    # ---------------- CLASSIFICATION (10 core + 3 optional) ----------------
    "logistic_regression": {
        "conditional_notes": (
            "L2 regularization strength C is sampled on a logarithmic scale.",
            "Solver choice is restricted to registry-allowlisted solvers compatible with the task.",
        ),
        "params": (
            SearchParamSpec(
                name="C",
                param_type="float",
                distribution="log",
                default=1.0,
                description="Inverse regularization strength (log scale).",
                low=0.01,
                high=100.0,
                grid_values=(0.05, 0.25, 1.0, 5.0, 20.0),
            ),
            SearchParamSpec(
                name="solver",
                param_type="choice",
                distribution="categorical",
                default="lbfgs",
                description="Optimization solver.",
                choices=("lbfgs", "liblinear", "saga"),
                grid_values=("lbfgs", "saga"),
            ),
            SearchParamSpec(
                name="class_weight",
                param_type="choice",
                distribution="categorical",
                default=None,
                description="Optional balanced class weighting.",
                choices=(None, "balanced"),
                grid_values=(None, "balanced"),
                nullable=True,
                enabled_by_default=False,
            ),
        ),
    },
    "knn_classifier": {
        "params": (
            SearchParamSpec(
                name="n_neighbors",
                param_type="int",
                distribution="linear",
                default=5,
                description="Number of nearest neighbors.",
                low=3,
                high=31,
                step=2,
                grid_values=(3, 5, 9, 15, 25),
            ),
            SearchParamSpec(
                name="weights",
                param_type="choice",
                distribution="categorical",
                default="uniform",
                description="Neighbor weighting strategy.",
                choices=("uniform", "distance"),
                grid_values=("uniform", "distance"),
            ),
            SearchParamSpec(
                name="metric",
                param_type="choice",
                distribution="categorical",
                default="minkowski",
                description="Distance metric.",
                choices=("minkowski", "euclidean", "manhattan"),
                grid_values=("euclidean", "manhattan"),
            ),
        ),
    },
    "gaussian_nb": {
        "params": (
            SearchParamSpec(
                name="var_smoothing",
                param_type="float",
                distribution="log",
                default=1e-9,
                description="Variance smoothing stability term (log scale).",
                low=1e-11,
                high=1e-4,
                grid_values=(1e-11, 1e-9, 1e-7, 1e-5),
            ),
        ),
    },
    "decision_tree_classifier": {
        "params": (
            SearchParamSpec(
                name="criterion",
                param_type="choice",
                distribution="categorical",
                default="gini",
                description="Impurity splitting criterion.",
                choices=("gini", "entropy", "log_loss"),
                grid_values=("gini", "entropy"),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=8,
                description="Maximum tree depth (None = unlimited).",
                low=2,
                high=20,
                step=2,
                nullable=True,
                grid_values=(3, 6, 10, None),
            ),
            SearchParamSpec(
                name="min_samples_split",
                param_type="int",
                distribution="linear",
                default=2,
                description="Minimum samples required to split an internal node.",
                low=2,
                high=20,
                step=2,
                grid_values=(2, 5, 10),
            ),
            SearchParamSpec(
                name="min_samples_leaf",
                param_type="int",
                distribution="linear",
                default=1,
                description="Minimum samples required at each leaf node.",
                low=1,
                high=15,
                step=1,
                grid_values=(1, 3, 6),
                enabled_by_default=False,
            ),
        ),
    },
    "random_forest_classifier": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of trees in the forest.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=None,
                description="Maximum tree depth (None = unlimited).",
                low=4,
                high=24,
                step=4,
                nullable=True,
                grid_values=(6, 12, None),
            ),
            SearchParamSpec(
                name="min_samples_split",
                param_type="int",
                distribution="linear",
                default=2,
                description="Minimum samples to split a node.",
                low=2,
                high=20,
                step=2,
                grid_values=(2, 5, 10),
            ),
            SearchParamSpec(
                name="min_samples_leaf",
                param_type="int",
                distribution="linear",
                default=1,
                description="Minimum samples at a leaf node.",
                low=1,
                high=10,
                step=1,
                grid_values=(1, 2, 4),
                enabled_by_default=False,
            ),
            SearchParamSpec(
                name="max_features",
                param_type="choice",
                distribution="categorical",
                default="sqrt",
                description="Feature subset size considered at each split.",
                choices=("sqrt", "log2", None),
                grid_values=("sqrt", "log2"),
                nullable=True,
                enabled_by_default=False,
            ),
        ),
    },
    "extra_trees_classifier": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of randomized trees.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=None,
                description="Maximum tree depth (None = unlimited).",
                low=4,
                high=24,
                step=4,
                nullable=True,
                grid_values=(6, 12, None),
            ),
            SearchParamSpec(
                name="min_samples_split",
                param_type="int",
                distribution="linear",
                default=2,
                description="Minimum samples to split a node.",
                low=2,
                high=20,
                step=2,
                grid_values=(2, 5, 10),
            ),
            SearchParamSpec(
                name="min_samples_leaf",
                param_type="int",
                distribution="linear",
                default=1,
                description="Minimum samples at a leaf node.",
                low=1,
                high=10,
                step=1,
                grid_values=(1, 2, 4),
                enabled_by_default=False,
            ),
        ),
    },
    "svc": {
        "conditional_notes": (
            "Parameter 'gamma' applies only when kernel is 'rbf', 'poly', or 'sigmoid'; ignored for 'linear'.",
        ),
        "params": (
            SearchParamSpec(
                name="C",
                param_type="float",
                distribution="log",
                default=1.0,
                description="Regularization penalty C (log scale).",
                low=0.05,
                high=50.0,
                grid_values=(0.1, 1.0, 10.0),
            ),
            SearchParamSpec(
                name="kernel",
                param_type="choice",
                distribution="categorical",
                default="rbf",
                description="Kernel function.",
                choices=("rbf", "linear", "poly", "sigmoid"),
                grid_values=("rbf", "linear"),
            ),
            SearchParamSpec(
                name="gamma",
                param_type="choice",
                distribution="categorical",
                default="scale",
                description="Kernel coefficient (only active for non-linear kernels).",
                choices=("scale", "auto"),
                grid_values=("scale", "auto"),
                conditional_on="kernel",
                conditional_values=("rbf", "poly", "sigmoid"),
            ),
        ),
    },
    "adaboost_classifier": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=50,
                description="Maximum number of boosting estimators.",
                low=25,
                high=200,
                step=25,
                grid_values=(25, 50, 100, 150),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=1.0,
                description="Weight applied to each classifier at each boosting iteration.",
                low=0.05,
                high=2.0,
                grid_values=(0.1, 0.5, 1.0, 1.5),
            ),
        ),
    },
    "gradient_boosting_classifier": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of boosting stages.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Shrinkage learning rate (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int",
                distribution="linear",
                default=3,
                description="Maximum depth of individual regression estimators.",
                low=2,
                high=8,
                step=1,
                grid_values=(2, 3, 5),
            ),
            SearchParamSpec(
                name="subsample",
                param_type="float",
                distribution="linear",
                default=1.0,
                description="Fraction of samples used per boosting stage.",
                low=0.6,
                high=1.0,
                step=0.1,
                grid_values=(0.8, 1.0),
                enabled_by_default=False,
            ),
        ),
    },
    "hist_gradient_boosting_classifier": {
        "params": (
            SearchParamSpec(
                name="max_iter",
                param_type="int",
                distribution="linear",
                default=100,
                description="Maximum number of boosting iterations.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Learning rate (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=None,
                description="Maximum depth of each tree (None = unlimited).",
                low=3,
                high=15,
                step=3,
                nullable=True,
                grid_values=(4, 8, None),
            ),
            SearchParamSpec(
                name="max_leaf_nodes",
                param_type="int",
                distribution="linear",
                default=31,
                description="Maximum number of leaf nodes per tree.",
                low=15,
                high=95,
                step=16,
                grid_values=(15, 31, 63),
                enabled_by_default=False,
            ),
        ),
    },
    "xgb_classifier": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of boosting rounds.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Step size shrinkage (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int",
                distribution="linear",
                default=6,
                description="Maximum tree depth.",
                low=3,
                high=10,
                step=1,
                grid_values=(3, 6, 9),
            ),
        ),
    },
    "lgbm_classifier": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of boosted trees.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Boosting learning rate (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="num_leaves",
                param_type="int",
                distribution="linear",
                default=31,
                description="Maximum tree leaves for base learners.",
                low=15,
                high=95,
                step=16,
                grid_values=(15, 31, 63),
            ),
        ),
    },
    "catboost_classifier": {
        "params": (
            SearchParamSpec(
                name="iterations",
                param_type="int",
                distribution="linear",
                default=200,
                description="Maximum number of trees.",
                low=100,
                high=400,
                step=100,
                grid_values=(100, 200, 300),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Boosting learning rate (log scale).",
                low=0.02,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="depth",
                param_type="int",
                distribution="linear",
                default=6,
                description="Depth of symmetric trees.",
                low=4,
                high=8,
                step=2,
                grid_values=(4, 6, 8),
            ),
        ),
    },
    # ---------------- REGRESSION (13 core + 3 optional) ----------------
    "linear_regression": {
        "params": (
            SearchParamSpec(
                name="fit_intercept",
                param_type="bool",
                distribution="categorical",
                default=True,
                description="Whether to calculate the intercept for this model.",
                choices=(True, False),
                grid_values=(True, False),
            ),
            SearchParamSpec(
                name="positive",
                param_type="bool",
                distribution="categorical",
                default=False,
                description="Force regression coefficients to be non-negative.",
                choices=(False, True),
                grid_values=(False, True),
                enabled_by_default=False,
            ),
        ),
    },
    "ridge_regressor": {
        "conditional_notes": ("Regularization strength alpha is sampled on a logarithmic scale.",),
        "params": (
            SearchParamSpec(
                name="alpha",
                param_type="float",
                distribution="log",
                default=1.0,
                description="L2 regularization strength (log scale).",
                low=0.001,
                high=1000.0,
                grid_values=(0.01, 0.1, 1.0, 10.0, 100.0),
            ),
            SearchParamSpec(
                name="solver",
                param_type="choice",
                distribution="categorical",
                default="auto",
                description="Computational solver.",
                choices=("auto", "svd", "cholesky", "lsqr", "sag", "saga"),
                grid_values=("auto", "svd"),
                enabled_by_default=False,
            ),
        ),
    },
    "lasso_regressor": {
        "params": (
            SearchParamSpec(
                name="alpha",
                param_type="float",
                distribution="log",
                default=0.1,
                description="L1 regularization strength (log scale).",
                low=0.001,
                high=100.0,
                grid_values=(0.005, 0.05, 0.1, 1.0, 10.0),
            ),
            SearchParamSpec(
                name="selection",
                param_type="choice",
                distribution="categorical",
                default="cyclic",
                description="Coordinate descent update order.",
                choices=("cyclic", "random"),
                grid_values=("cyclic", "random"),
                enabled_by_default=False,
            ),
        ),
    },
    "elastic_net_regressor": {
        "params": (
            SearchParamSpec(
                name="alpha",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Combined L1/L2 regularization strength (log scale).",
                low=0.001,
                high=100.0,
                grid_values=(0.01, 0.1, 1.0, 10.0),
            ),
            SearchParamSpec(
                name="l1_ratio",
                param_type="float",
                distribution="linear",
                default=0.5,
                description="ElasticNet mixing ratio between L2 (0) and L1 (1).",
                low=0.1,
                high=0.9,
                step=0.2,
                grid_values=(0.2, 0.5, 0.8),
            ),
        ),
    },
    "huber_regressor": {
        "params": (
            SearchParamSpec(
                name="epsilon",
                param_type="float",
                distribution="linear",
                default=1.35,
                description="Outlier robustness threshold (>= 1.01).",
                low=1.1,
                high=2.5,
                step=0.2,
                grid_values=(1.15, 1.35, 1.75, 2.2),
            ),
            SearchParamSpec(
                name="alpha",
                param_type="float",
                distribution="log",
                default=0.0001,
                description="L2 regularization strength (log scale).",
                low=1e-5,
                high=10.0,
                grid_values=(0.0001, 0.01, 0.1, 1.0),
            ),
        ),
    },
    "knn_regressor": {
        "params": (
            SearchParamSpec(
                name="n_neighbors",
                param_type="int",
                distribution="linear",
                default=5,
                description="Number of nearest neighbors.",
                low=3,
                high=31,
                step=2,
                grid_values=(3, 5, 9, 15, 25),
            ),
            SearchParamSpec(
                name="weights",
                param_type="choice",
                distribution="categorical",
                default="uniform",
                description="Neighbor weighting strategy.",
                choices=("uniform", "distance"),
                grid_values=("uniform", "distance"),
            ),
            SearchParamSpec(
                name="metric",
                param_type="choice",
                distribution="categorical",
                default="minkowski",
                description="Distance metric.",
                choices=("minkowski", "euclidean", "manhattan"),
                grid_values=("euclidean", "manhattan"),
            ),
        ),
    },
    "decision_tree_regressor": {
        "params": (
            SearchParamSpec(
                name="criterion",
                param_type="choice",
                distribution="categorical",
                default="squared_error",
                description="Split quality criterion.",
                choices=("squared_error", "friedman_mse", "absolute_error"),
                grid_values=("squared_error", "absolute_error"),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=8,
                description="Maximum tree depth (None = unlimited).",
                low=2,
                high=20,
                step=2,
                nullable=True,
                grid_values=(3, 6, 10, None),
            ),
            SearchParamSpec(
                name="min_samples_split",
                param_type="int",
                distribution="linear",
                default=2,
                description="Minimum samples to split an internal node.",
                low=2,
                high=20,
                step=2,
                grid_values=(2, 5, 10),
            ),
            SearchParamSpec(
                name="min_samples_leaf",
                param_type="int",
                distribution="linear",
                default=1,
                description="Minimum samples at each leaf.",
                low=1,
                high=15,
                step=1,
                grid_values=(1, 3, 6),
                enabled_by_default=False,
            ),
        ),
    },
    "random_forest_regressor": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of trees in the forest.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=None,
                description="Maximum tree depth (None = unlimited).",
                low=4,
                high=24,
                step=4,
                nullable=True,
                grid_values=(6, 12, None),
            ),
            SearchParamSpec(
                name="min_samples_split",
                param_type="int",
                distribution="linear",
                default=2,
                description="Minimum samples to split a node.",
                low=2,
                high=20,
                step=2,
                grid_values=(2, 5, 10),
            ),
            SearchParamSpec(
                name="min_samples_leaf",
                param_type="int",
                distribution="linear",
                default=1,
                description="Minimum samples at a leaf node.",
                low=1,
                high=10,
                step=1,
                grid_values=(1, 2, 4),
                enabled_by_default=False,
            ),
            SearchParamSpec(
                name="max_features",
                param_type="choice",
                distribution="categorical",
                default=1.0,
                description="Fraction/strategy of features considered at each split.",
                choices=(1.0, "sqrt", "log2"),
                grid_values=(1.0, "sqrt"),
                enabled_by_default=False,
            ),
        ),
    },
    "extra_trees_regressor": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of randomized trees.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=None,
                description="Maximum tree depth (None = unlimited).",
                low=4,
                high=24,
                step=4,
                nullable=True,
                grid_values=(6, 12, None),
            ),
            SearchParamSpec(
                name="min_samples_split",
                param_type="int",
                distribution="linear",
                default=2,
                description="Minimum samples to split a node.",
                low=2,
                high=20,
                step=2,
                grid_values=(2, 5, 10),
            ),
            SearchParamSpec(
                name="min_samples_leaf",
                param_type="int",
                distribution="linear",
                default=1,
                description="Minimum samples at a leaf node.",
                low=1,
                high=10,
                step=1,
                grid_values=(1, 2, 4),
                enabled_by_default=False,
            ),
        ),
    },
    "svr": {
        "conditional_notes": (
            "Parameter 'gamma' applies only when kernel is 'rbf', 'poly', or 'sigmoid'; ignored for 'linear'.",
        ),
        "params": (
            SearchParamSpec(
                name="C",
                param_type="float",
                distribution="log",
                default=1.0,
                description="Regularization penalty C (log scale).",
                low=0.05,
                high=100.0,
                grid_values=(0.1, 1.0, 10.0),
            ),
            SearchParamSpec(
                name="epsilon",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Epsilon-tube insensitive margin (log scale).",
                low=0.01,
                high=2.0,
                grid_values=(0.05, 0.1, 0.5),
            ),
            SearchParamSpec(
                name="kernel",
                param_type="choice",
                distribution="categorical",
                default="rbf",
                description="Kernel function.",
                choices=("rbf", "linear", "poly", "sigmoid"),
                grid_values=("rbf", "linear"),
            ),
            SearchParamSpec(
                name="gamma",
                param_type="choice",
                distribution="categorical",
                default="scale",
                description="Kernel coefficient (active for non-linear kernels only).",
                choices=("scale", "auto"),
                grid_values=("scale", "auto"),
                conditional_on="kernel",
                conditional_values=("rbf", "poly", "sigmoid"),
            ),
        ),
    },
    "adaboost_regressor": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=50,
                description="Maximum number of boosting estimators.",
                low=25,
                high=200,
                step=25,
                grid_values=(25, 50, 100),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=1.0,
                description="Weight applied to each regressor at each boosting iteration.",
                low=0.05,
                high=2.0,
                grid_values=(0.1, 0.5, 1.0),
            ),
            SearchParamSpec(
                name="loss",
                param_type="choice",
                distribution="categorical",
                default="linear",
                description="Loss function used when updating weights.",
                choices=("linear", "square", "exponential"),
                grid_values=("linear", "square"),
                enabled_by_default=False,
            ),
        ),
    },
    "gradient_boosting_regressor": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of boosting stages.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Shrinkage learning rate (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int",
                distribution="linear",
                default=3,
                description="Maximum depth of individual regression estimators.",
                low=2,
                high=8,
                step=1,
                grid_values=(2, 3, 5),
            ),
            SearchParamSpec(
                name="loss",
                param_type="choice",
                distribution="categorical",
                default="squared_error",
                description="Loss function to optimize.",
                choices=("squared_error", "absolute_error", "huber"),
                grid_values=("squared_error", "huber"),
                enabled_by_default=False,
            ),
            SearchParamSpec(
                name="subsample",
                param_type="float",
                distribution="linear",
                default=1.0,
                description="Fraction of samples used per boosting stage.",
                low=0.6,
                high=1.0,
                step=0.1,
                grid_values=(0.8, 1.0),
                enabled_by_default=False,
            ),
        ),
    },
    "hist_gradient_boosting_regressor": {
        "params": (
            SearchParamSpec(
                name="max_iter",
                param_type="int",
                distribution="linear",
                default=100,
                description="Maximum number of boosting iterations.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Learning rate (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int_or_none",
                distribution="linear",
                default=None,
                description="Maximum depth of each tree (None = unlimited).",
                low=3,
                high=15,
                step=3,
                nullable=True,
                grid_values=(4, 8, None),
            ),
            SearchParamSpec(
                name="loss",
                param_type="choice",
                distribution="categorical",
                default="squared_error",
                description="Loss function to optimize.",
                choices=("squared_error", "absolute_error"),
                grid_values=("squared_error", "absolute_error"),
                enabled_by_default=False,
            ),
        ),
    },
    "xgb_regressor": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of boosting rounds.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Step size shrinkage (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="max_depth",
                param_type="int",
                distribution="linear",
                default=6,
                description="Maximum tree depth.",
                low=3,
                high=10,
                step=1,
                grid_values=(3, 6, 9),
            ),
        ),
    },
    "lgbm_regressor": {
        "params": (
            SearchParamSpec(
                name="n_estimators",
                param_type="int",
                distribution="linear",
                default=100,
                description="Number of boosted trees.",
                low=50,
                high=250,
                step=50,
                grid_values=(50, 100, 200),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Boosting learning rate (log scale).",
                low=0.01,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="num_leaves",
                param_type="int",
                distribution="linear",
                default=31,
                description="Maximum tree leaves for base learners.",
                low=15,
                high=95,
                step=16,
                grid_values=(15, 31, 63),
            ),
        ),
    },
    "catboost_regressor": {
        "params": (
            SearchParamSpec(
                name="iterations",
                param_type="int",
                distribution="linear",
                default=200,
                description="Maximum number of trees.",
                low=100,
                high=400,
                step=100,
                grid_values=(100, 200, 300),
            ),
            SearchParamSpec(
                name="learning_rate",
                param_type="float",
                distribution="log",
                default=0.1,
                description="Boosting learning rate (log scale).",
                low=0.02,
                high=0.3,
                grid_values=(0.03, 0.1, 0.2),
            ),
            SearchParamSpec(
                name="depth",
                param_type="int",
                distribution="linear",
                default=6,
                description="Depth of symmetric trees.",
                low=4,
                high=8,
                step=2,
                grid_values=(4, 6, 8),
            ),
        ),
    },
}


def is_param_active(param: SearchParamSpec, chosen_params: dict[str, Any]) -> bool:
    """Return True if a conditional parameter applies given already-chosen parent values."""
    if not param.conditional_on:
        return True
    parent_val = chosen_params.get(param.conditional_on)
    return parent_val in param.conditional_values


def canonicalize_hyperparameters(
    model_id: str,
    params: dict[str, Any],
    space: ModelSearchSpace,
) -> dict[str, Any]:
    """Drop inactive conditional parameters so equivalent configs share one canonical signature."""
    cleaned = dict(params)
    for p in space.params:
        if p.conditional_on and not is_param_active(p, cleaned):
            cleaned.pop(p.name, None)
    # Guard against redundant/incompatible solver combinations
    if model_id == "logistic_regression" and cleaned.get("solver") == "liblinear":
        cleaned["solver"] = "liblinear"
    return cleaned


def _values_for_grid_param(param: SearchParamSpec) -> tuple[Any, ...]:
    if param.grid_values:
        return param.grid_values
    if param.choices:
        return param.choices
    if param.param_type == "bool":
        return (True, False)
    if param.low is not None and param.high is not None:
        if param.param_type in ("int", "int_or_none"):
            step = int(param.step or max(1, (int(param.high) - int(param.low)) // 3))
            vals: list[Any] = list(range(int(param.low), int(param.high) + 1, max(1, step)))
            if param.nullable and None not in vals:
                vals.append(None)
            return tuple(vals)
        if param.distribution == "log" and float(param.low) > 0:
            lo = math.log10(float(param.low))
            hi = math.log10(float(param.high))
            return tuple(round(10 ** (lo + (hi - lo) * i / 3.0), 6) for i in range(4))
        lo_f, hi_f = float(param.low), float(param.high)
        return tuple(round(lo_f + (hi_f - lo_f) * i / 3.0, 6) for i in range(4))
    return (param.default,)


def count_grid_combinations(
    space: ModelSearchSpace,
    *,
    max_cap: int | None = None,
) -> int:
    """Count exact valid grid combinations respecting conditional parameter rules without materializing."""
    enabled = [p for p in space.params if p.enabled_by_default]
    if not enabled:
        return 1

    # Order unconditional parameters before conditional children
    unconditional = [p for p in enabled if not p.conditional_on]
    conditional = [p for p in enabled if p.conditional_on]
    ordered = [*unconditional, *conditional]

    total = 0

    def _recurse(idx: int, current: dict[str, Any]) -> None:
        nonlocal total
        if max_cap is not None and total > max_cap:
            return
        if idx == len(ordered):
            total += 1
            return
        p = ordered[idx]
        if not is_param_active(p, current):
            _recurse(idx + 1, current)
            return
        vals = _values_for_grid_param(p)
        if not vals:
            return
        for v in vals:
            current[p.name] = v
            _recurse(idx + 1, current)
        current.pop(p.name, None)

    _recurse(0, {})
    return total


def get_model_search_space(
    model_id: str,
    *,
    require_available: bool = False,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> ModelSearchSpace:
    """Return authoritative search space for a registered non-baseline algorithm."""
    spec: ModelSpec = registry.get(model_id)
    if spec.is_baseline:
        raise SearchSpaceError(
            f"Baseline algorithm '{model_id}' does not expose a hyperparameter search space."
        )
    available = spec.is_available()
    if require_available and not available:
        raise ModelDependencyError(
            spec.dependency_note()
            or f"Optional algorithm '{model_id}' is unavailable in this environment."
        )

    raw = _RAW_SEARCH_SPACE_DEFS.get(model_id)
    if raw is None:
        raise SearchSpaceError(f"No hyperparameter search space registered for '{model_id}'.")

    # Optional models expose search space parameters only when their dependencies are available
    params: tuple[SearchParamSpec, ...] = tuple(raw["params"]) if available else ()
    notes: tuple[str, ...] = tuple(raw.get("conditional_notes", ()))
    return ModelSearchSpace(
        model_id=spec.id,
        display_name=spec.display_name,
        task_family=spec.task_family,
        available=available,
        dependency_note=spec.dependency_note(),
        params=params,
        conditional_notes=notes,
    )


def list_model_search_spaces(
    *,
    task_family: str | None = None,
    available_only: bool = True,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> list[ModelSearchSpace]:
    """List authoritative search spaces across all non-baseline models."""
    spaces: list[ModelSearchSpace] = []
    for spec in registry.list_models(
        task_family=task_family,
        available_only=available_only,
        include_baselines=False,
    ):
        if spec.id in _RAW_SEARCH_SPACE_DEFS:
            spaces.append(get_model_search_space(spec.id, registry=registry))
    return spaces


def _validate_single_value_against_model_hp(
    hp_spec: HyperparameterSpec, value: Any, model_id: str
) -> Any:
    if value is None:
        if hp_spec.nullable or None in hp_spec.choices:
            return None
        raise SearchSpaceError(f"Search value for '{hp_spec.name}' on '{model_id}' cannot be null.")
    if hp_spec.param_type == "bool":
        if not isinstance(value, bool):
            raise SearchSpaceError(
                f"Search value for '{hp_spec.name}' on '{model_id}' must be boolean."
            )
        return value
    if hp_spec.param_type in ("int", "int_or_none"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise SearchSpaceError(
                f"Search value for '{hp_spec.name}' on '{model_id}' must be an integer."
            )
        if hp_spec.min_value is not None and value < int(hp_spec.min_value):
            raise SearchSpaceError(
                f"Search value {value} for '{hp_spec.name}' on '{model_id}' is below "
                f"permitted minimum {hp_spec.min_value}."
            )
        if hp_spec.max_value is not None and value > int(hp_spec.max_value):
            raise SearchSpaceError(
                f"Search value {value} for '{hp_spec.name}' on '{model_id}' exceeds "
                f"permitted maximum {hp_spec.max_value}."
            )
        return value
    if hp_spec.param_type == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SearchSpaceError(
                f"Search value for '{hp_spec.name}' on '{model_id}' must be a finite number."
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise SearchSpaceError(
                f"Search value for '{hp_spec.name}' on '{model_id}' must be finite."
            )
        if hp_spec.min_value is not None and fval < float(hp_spec.min_value):
            raise SearchSpaceError(
                f"Search value {fval} for '{hp_spec.name}' on '{model_id}' is below "
                f"permitted minimum {hp_spec.min_value}."
            )
        if hp_spec.max_value is not None and fval > float(hp_spec.max_value):
            raise SearchSpaceError(
                f"Search value {fval} for '{hp_spec.name}' on '{model_id}' exceeds "
                f"permitted maximum {hp_spec.max_value}."
            )
        return fval
    if hp_spec.param_type == "choice":
        if value not in hp_spec.choices:
            raise SearchSpaceError(
                f"Search choice {value!r} for '{hp_spec.name}' on '{model_id}' is not allowlisted."
            )
        return value
    raise SearchSpaceError(f"Unsupported hyperparameter type '{hp_spec.param_type}'.")


def apply_search_space_override(
    model_id: str,
    override_params: dict[str, dict[str, Any]] | None,
    *,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> ModelSearchSpace:
    """Apply and strictly validate user-edited search space overrides against the model registry."""
    base_space = get_model_search_space(model_id, require_available=True, registry=registry)
    if not override_params:
        return base_space

    model_spec = registry.get(model_id)
    hp_by_name = {h.name: h for h in model_spec.hyperparameters}
    base_by_name = {p.name: p for p in base_space.params}

    unknown = [k for k in override_params if k not in base_by_name]
    if unknown:
        raise SearchSpaceError(
            f"Unknown or unsearchable hyperparameter(s) for '{model_id}': {', '.join(unknown)}."
        )

    updated: list[SearchParamSpec] = []
    for base_p in base_space.params:
        ov = override_params.get(base_p.name)
        if ov is None:
            updated.append(base_p)
            continue

        hp_spec = hp_by_name[base_p.name]
        enabled = bool(ov.get("enabled", base_p.enabled_by_default))
        dist = str(ov.get("distribution", base_p.distribution))
        if dist not in VALID_DISTRIBUTIONS:
            raise SearchSpaceError(
                f"Invalid distribution '{dist}' for '{base_p.name}' on '{model_id}'."
            )

        low = ov.get("low", base_p.low)
        high = ov.get("high", base_p.high)
        step = ov.get("step", base_p.step)
        choices_raw = ov.get("choices", list(base_p.choices))
        grid_raw = ov.get("grid_values", list(base_p.grid_values))

        if base_p.param_type in ("int", "float", "int_or_none") and dist in ("linear", "log"):
            if low is None or high is None:
                raise SearchSpaceError(
                    f"Range parameter '{base_p.name}' on '{model_id}' requires both low and high."
                )
            low = _validate_single_value_against_model_hp(hp_spec, low, model_id)
            high = _validate_single_value_against_model_hp(hp_spec, high, model_id)
            if float(low) > float(high):
                raise SearchSpaceError(
                    f"Parameter '{base_p.name}' on '{model_id}' has low ({low}) > high ({high})."
                )
            if dist == "log" and float(low) <= 0.0:
                raise SearchSpaceError(
                    f"Logarithmic distribution for '{base_p.name}' on '{model_id}' requires low > 0."
                )
            if step is not None:
                if isinstance(step, bool) or not isinstance(step, (int, float)) or float(step) <= 0:
                    raise SearchSpaceError(
                        f"Step for '{base_p.name}' on '{model_id}' must be a positive number."
                    )

        validated_choices: tuple[Any, ...] = ()
        if choices_raw:
            if not isinstance(choices_raw, (list, tuple)):
                raise SearchSpaceError(f"Choices for '{base_p.name}' must be a list.")
            seen_c: list[Any] = []
            for item in choices_raw:
                v = _validate_single_value_against_model_hp(hp_spec, item, model_id)
                if v not in seen_c:
                    seen_c.append(v)
            validated_choices = tuple(seen_c)

        validated_grid: tuple[Any, ...] = ()
        if grid_raw:
            if not isinstance(grid_raw, (list, tuple)):
                raise SearchSpaceError(f"grid_values for '{base_p.name}' must be a list.")
            if len(grid_raw) > 25:
                raise SearchSpaceError(
                    f"grid_values for '{base_p.name}' cannot exceed 25 distinct entries."
                )
            seen_g: list[Any] = []
            for item in grid_raw:
                v = _validate_single_value_against_model_hp(hp_spec, item, model_id)
                if v not in seen_g:
                    seen_g.append(v)
            validated_grid = tuple(seen_g)

        if (
            enabled
            and base_p.param_type in ("choice", "bool")
            and not validated_choices
            and not validated_grid
        ):
            raise SearchSpaceError(
                f"Enabled categorical parameter '{base_p.name}' on '{model_id}' requires at least one choice."
            )

        updated.append(
            SearchParamSpec(
                name=base_p.name,
                param_type=base_p.param_type,
                distribution=dist,
                default=base_p.default,
                description=base_p.description,
                low=low,
                high=high,
                step=step,
                choices=validated_choices,
                grid_values=validated_grid,
                nullable=base_p.nullable,
                enabled_by_default=enabled,
                conditional_on=base_p.conditional_on,
                conditional_values=base_p.conditional_values,
            )
        )

    return ModelSearchSpace(
        model_id=base_space.model_id,
        display_name=base_space.display_name,
        task_family=base_space.task_family,
        available=base_space.available,
        dependency_note=base_space.dependency_note,
        params=tuple(updated),
        conditional_notes=base_space.conditional_notes,
    )
