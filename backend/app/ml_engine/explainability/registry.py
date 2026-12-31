"""Authoritative Explainable AI (XAI) capability registry and compatibility rules."""

from dataclasses import asdict, dataclass
import importlib.util
from typing import Any

from app.ml_engine.explainability.common import ExplanationMethodId, ExplanationScope
from app.ml_engine.explainability.exceptions import ExplainabilityConfigError
from app.ml_engine.training.registry import ModelSpec

ALL_PROBLEM_TYPES = (
    "binary_classification",
    "multiclass_classification",
    "regression",
)

TREE_ENSEMBLE_MODEL_IDS = frozenset(
    {
        "decision_tree_classifier",
        "random_forest_classifier",
        "extra_trees_classifier",
        "adaboost_classifier",
        "gradient_boosting_classifier",
        "xgb_classifier",
        "lgbm_classifier",
        "catboost_classifier",
        "decision_tree_regressor",
        "random_forest_regressor",
        "extra_trees_regressor",
        "adaboost_regressor",
        "gradient_boosting_regressor",
        "xgb_regressor",
        "lgbm_regressor",
        "catboost_regressor",
    }
)

LINEAR_MODEL_IDS = frozenset(
    {
        "logistic_regression",
        "linear_regression",
        "ridge_regressor",
        "lasso_regressor",
        "elastic_net_regressor",
        "huber_regressor",
        "svc",
        "svr",
    }
)


@dataclass(frozen=True)
class ExplanationMethodSpec:
    """Declarative specification for one explanation method."""

    id: str
    display_name: str
    description: str
    scope: str
    supported_problem_types: tuple[str, ...]
    compatible_model_ids: tuple[str, ...]  # empty tuple means model-agnostic (subject to rules)
    model_agnostic: bool
    required_capabilities: tuple[str, ...]
    required_data_representation: str  # "original_features" | "transformed_features" | "either"
    computational_cost: str  # "low" | "medium" | "high"
    is_optional: bool = False
    optional_package: str | None = None
    limitations: tuple[str, ...] = ()

    def is_available(self) -> bool:
        if not self.is_optional or not self.optional_package:
            return True
        return importlib.util.find_spec(self.optional_package) is not None

    def dependency_note(self) -> str | None:
        if self.is_available():
            return None
        return (
            f"Optional dependency '{self.optional_package}' is not installed in this environment. "
            "Core scikit-learn explanation methods remain fully available."
        )

    def check_compatibility(
        self,
        model_spec: ModelSpec,
        *,
        problem_type: str,
        estimator: Any = None,
    ) -> tuple[bool, bool, list[str]]:
        """Return `(compatible, available, reasons)` for a given model and problem type."""
        reasons: list[str] = []
        available = self.is_available()
        if not available and self.dependency_note():
            reasons.append(self.dependency_note() or "")

        if problem_type not in self.supported_problem_types:
            reasons.append(f"Method '{self.id}' does not support problem type '{problem_type}'.")

        if model_spec.is_baseline:
            reasons.append(
                f"Baseline dummy model '{model_spec.id}' does not learn feature relationships."
            )

        if not self.model_agnostic and model_spec.id not in self.compatible_model_ids:
            reasons.append(
                f"Model '{model_spec.id}' ({model_spec.display_name}) does not support "
                f"'{self.display_name}'."
            )

        if self.id == ExplanationMethodId.LINEAR_COEFFICIENTS.value and model_spec.id in {
            "svc",
            "svr",
        }:
            kernel = getattr(estimator, "kernel", None) if estimator is not None else None
            if estimator is not None and kernel != "linear":
                reasons.append(
                    f"'{model_spec.id}' with kernel='{kernel}' has no linear primal coefficients; "
                    "only kernel='linear' supports linear coefficient analysis."
                )

        if self.id == ExplanationMethodId.NATIVE_IMPORTANCE.value and estimator is not None:
            if not hasattr(estimator, "feature_importances_"):
                reasons.append(
                    f"Fitted estimator '{model_spec.id}' does not expose `feature_importances_`."
                )

        # If the only reason is missing optional package, model is compatible but unavailable.
        if not available:
            compatible_only = (
                problem_type in self.supported_problem_types
                and not model_spec.is_baseline
                and (self.model_agnostic or model_spec.id in self.compatible_model_ids)
            )
            return compatible_only, False, reasons
        return len(reasons) == 0, True, reasons

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["supported_problem_types"] = list(self.supported_problem_types)
        data["compatible_model_ids"] = list(self.compatible_model_ids)
        data["required_capabilities"] = list(self.required_capabilities)
        data["limitations"] = list(self.limitations)
        data["available"] = self.is_available()
        data["dependency_note"] = self.dependency_note()
        return data


class ExplanationRegistry:
    """Authoritative registry of supported explanation methods."""

    def __init__(self) -> None:
        self._specs: dict[str, ExplanationMethodSpec] = {}

    def register(self, spec: ExplanationMethodSpec) -> None:
        self._specs[spec.id] = spec

    def get(self, method_id: str) -> ExplanationMethodSpec:
        spec = self._specs.get(method_id)
        if spec is None:
            raise ExplainabilityConfigError(
                f"Unknown or unsupported explanation method '{method_id}'."
            )
        return spec

    def list_methods(
        self,
        *,
        model_spec: ModelSpec | None = None,
        problem_type: str | None = None,
        estimator: Any = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for spec in self._specs.values():
            payload = spec.to_dict()
            if model_spec is not None and problem_type is not None:
                compatible, available, reasons = spec.check_compatibility(
                    model_spec,
                    problem_type=problem_type,
                    estimator=estimator,
                )
                payload["compatible"] = compatible
                payload["available"] = available
                payload["unavailability_reasons"] = reasons
            results.append(payload)
        return results


def build_default_explanation_registry() -> ExplanationRegistry:
    registry = ExplanationRegistry()
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.NATIVE_IMPORTANCE.value,
            display_name="Model-Native Feature Importance",
            description=(
                "Extracts impurity- or split-based feature importances directly from fitted "
                "tree and ensemble estimators."
            ),
            scope=ExplanationScope.GLOBAL.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=tuple(sorted(TREE_ENSEMBLE_MODEL_IDS)),
            model_agnostic=False,
            required_capabilities=("feature_importances_",),
            required_data_representation="transformed_features",
            computational_cost="low",
            limitations=(
                "Impurity-based importances can favor continuous or high-cardinality features.",
                "Correlated features can split or dilute native importance across predictors.",
                "Different algorithms define native importance differently; raw values are not "
                "directly comparable across model families.",
                "Does not establish causal effects.",
            ),
        )
    )
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.LINEAR_COEFFICIENTS.value,
            display_name="Linear Model Coefficients",
            description=(
                "Inspects signed weights and magnitudes of fitted linear models (and linear-kernel "
                "SVMs) in transformed feature and model output space."
            ),
            scope=ExplanationScope.GLOBAL.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=tuple(sorted(LINEAR_MODEL_IDS)),
            model_agnostic=False,
            required_capabilities=("coef_",),
            required_data_representation="transformed_features",
            computational_cost="low",
            limitations=(
                "Coefficient magnitudes depend on feature scaling and encoding.",
                "Multicollinearity can destabilize individual coefficient signs and magnitudes.",
                "For transformed targets (e.g., log1p), coefficients describe effects in the "
                "transformed target space rather than original target units.",
                "Does not establish causal effects.",
            ),
        )
    )
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.PERMUTATION_IMPORTANCE.value,
            display_name="Permutation Feature Importance",
            description=(
                "Model-agnostic importance measuring how much validation performance drops when "
                "each original input feature is randomly shuffled across repeats."
            ),
            scope=ExplanationScope.GLOBAL.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=(),
            model_agnostic=True,
            required_capabilities=("predict",),
            required_data_representation="original_features",
            computational_cost="medium",
            limitations=(
                "Correlated features can share or mask importance when one feature is permuted.",
                "Permuting features independently can create unrealistic combinations.",
                "Negative values can occur when random shuffling slightly improves metric noise.",
                "Never use test-set permutation importance for feature selection.",
            ),
        )
    )
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.SHAP.value,
            display_name="SHAP (SHapley Additive exPlanations)",
            description=(
                "Game-theoretic additive feature attributions for global summaries and local "
                "predictions using TreeExplainer, LinearExplainer, or bounded model-agnostic fallbacks."
            ),
            scope=ExplanationScope.BOTH.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=(),
            model_agnostic=True,
            required_capabilities=("predict",),
            required_data_representation="transformed_features",
            computational_cost="high",
            is_optional=True,
            optional_package="shap",
            limitations=(
                "Output space depends on explainer (log-odds, probability, or raw prediction).",
                "Background sample choice affects baseline expectation and attributions.",
                "Additivity holds in the explainer's output space, not necessarily after non-linear "
                "probability or target inverse transforms.",
                "Does not establish causal effects.",
            ),
        )
    )
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.LIME.value,
            display_name="LIME (Local Interpretable Model-agnostic Explanations)",
            description=(
                "Approximates local model behavior around a single observation using a sparse "
                "linear surrogate fitted on bounded perturbations."
            ),
            scope=ExplanationScope.LOCAL.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=(),
            model_agnostic=True,
            required_capabilities=("predict",),
            required_data_representation="original_features",
            computational_cost="medium",
            is_optional=True,
            optional_package="lime",
            limitations=(
                "LIME approximates model behavior locally; surrogate coefficients are not the "
                "actual trained model coefficients.",
                "Results can vary with random state, kernel width, and perturbation sample count.",
                "Does not establish causal effects.",
            ),
        )
    )
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.PARTIAL_DEPENDENCE.value,
            display_name="Partial Dependence Plot (PDP)",
            description=(
                "Shows the average marginal effect of one or two input features on fitted pipeline "
                "predictions across a reference data distribution."
            ),
            scope=ExplanationScope.GLOBAL.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=(),
            model_agnostic=True,
            required_capabilities=("predict",),
            required_data_representation="original_features",
            computational_cost="medium",
            limitations=(
                "Averages over reference observations; heterogeneous opposing effects can cancel out.",
                "Correlated features can produce unrealistic synthetic combinations in grid evaluation.",
                "Does not establish causal effects.",
            ),
        )
    )
    registry.register(
        ExplanationMethodSpec(
            id=ExplanationMethodId.ICE.value,
            display_name="Individual Conditional Expectation (ICE)",
            description=(
                "Plots per-observation prediction trajectories as a numerical feature varies across "
                "a grid, revealing heterogeneous feature responses alongside the average PDP."
            ),
            scope=ExplanationScope.GLOBAL.value,
            supported_problem_types=ALL_PROBLEM_TYPES,
            compatible_model_ids=(),
            model_agnostic=True,
            required_capabilities=("predict",),
            required_data_representation="original_features",
            computational_cost="medium",
            limitations=(
                "Curves are evaluated on a bounded sample of observations.",
                "Correlated features can create unrealistic off-manifold grid points.",
                "Shows fitted model response only; does not imply real-world causal effects.",
            ),
        )
    )
    return registry


DEFAULT_EXPLANATION_REGISTRY = build_default_explanation_registry()
