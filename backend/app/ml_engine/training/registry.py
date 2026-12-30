"""Extensible, authoritative ML model registry shared across backend and frontend."""

from dataclasses import asdict, dataclass, field
import importlib.util
from typing import Any

from app.ml_engine.training.exceptions import ModelNotFoundError


@dataclass(frozen=True)
class HyperparameterSpec:
    """Typed declarative specification for one allowlisted estimator hyperparameter."""

    name: str
    param_type: str  # "int" | "float" | "bool" | "choice" | "int_or_none" | "float_or_choice"
    default: Any
    description: str
    min_value: float | int | None = None
    max_value: float | int | None = None
    choices: tuple[Any, ...] = ()
    nullable: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["choices"] = list(self.choices)
        return data


@dataclass(frozen=True)
class ModelSpec:
    """Authoritative metadata for a registered supervised ML algorithm."""

    id: str
    display_name: str
    description: str
    category: str
    task_family: str  # "classification" | "regression"
    supported_problem_types: tuple[str, ...]
    hyperparameters: tuple[HyperparameterSpec, ...] = ()
    supports_predict_proba: bool = False
    supports_decision_function: bool = False
    supports_class_weight: bool = False
    supports_sample_weight: bool = False
    supports_random_state: bool = True
    supports_n_jobs: bool = False
    supports_sparse_input: bool = False
    supports_missing_values: bool = False
    scaling_recommended: bool = False
    computational_cost: str = "medium"  # "low" | "medium" | "high"
    cost_note: str = ""
    restrictions: str = ""
    is_baseline: bool = False
    is_optional: bool = False
    optional_package: str | None = None
    profiles: tuple[str, ...] = field(default_factory=tuple)

    def default_hyperparameters(self) -> dict[str, Any]:
        return {hp.name: hp.default for hp in self.hyperparameters}

    def is_available(self) -> bool:
        if not self.is_optional or not self.optional_package:
            return True
        return importlib.util.find_spec(self.optional_package) is not None

    def dependency_note(self) -> str | None:
        if self.is_available():
            return None
        return (
            f"Optional dependency '{self.optional_package}' is not installed in this environment. "
            "Core scikit-learn models remain fully available."
        )

    def to_dict(self) -> dict[str, Any]:
        available = self.is_available()
        return {
            "id": self.id,
            "display_name": self.display_name,
            "description": self.description,
            "category": self.category,
            "task_family": self.task_family,
            "supported_problem_types": list(self.supported_problem_types),
            "hyperparameters": [hp.to_dict() for hp in self.hyperparameters],
            "default_hyperparameters": self.default_hyperparameters(),
            "supports_predict_proba": self.supports_predict_proba,
            "supports_decision_function": self.supports_decision_function,
            "supports_class_weight": self.supports_class_weight,
            "supports_sample_weight": self.supports_sample_weight,
            "supports_random_state": self.supports_random_state,
            "supports_n_jobs": self.supports_n_jobs,
            "supports_sparse_input": self.supports_sparse_input,
            "supports_missing_values": self.supports_missing_values,
            "scaling_recommended": self.scaling_recommended,
            "computational_cost": self.computational_cost,
            "cost_note": self.cost_note,
            "restrictions": self.restrictions,
            "is_baseline": self.is_baseline,
            "is_optional": self.is_optional,
            "optional_package": self.optional_package,
            "profiles": list(self.profiles),
            "available": available,
            "dependency_note": self.dependency_note(),
        }


class ModelRegistry:
    """In-memory allowlist registry of supervised ML models."""

    def __init__(self) -> None:
        self._specs: dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.id] = spec

    def get(self, model_id: str) -> ModelSpec:
        spec = self._specs.get(model_id)
        if spec is None:
            raise ModelNotFoundError(f"Unknown or unsupported model identifier '{model_id}'.")
        return spec

    def list_models(
        self,
        *,
        task_family: str | None = None,
        problem_type: str | None = None,
        available_only: bool = False,
        include_baselines: bool = True,
    ) -> list[ModelSpec]:
        results: list[ModelSpec] = []
        for spec in self._specs.values():
            if task_family and spec.task_family != task_family:
                continue
            if problem_type and problem_type not in spec.supported_problem_types:
                continue
            if available_only and not spec.is_available():
                continue
            if not include_baselines and spec.is_baseline:
                continue
            results.append(spec)
        return results

    def list_profile_model_ids(
        self,
        profile: str,
        *,
        task_family: str = "classification",
        available_only: bool = True,
        include_baseline: bool = True,
    ) -> list[str]:
        ids: list[str] = []
        for spec in self.list_models(
            task_family=task_family,
            available_only=available_only,
            include_baselines=include_baseline,
        ):
            if profile in spec.profiles:
                ids.append(spec.id)
        return ids
