"""Validated, allowlisted model and training-run configuration schemas."""

from dataclasses import dataclass
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.common import (
    MAX_CANDIDATE_MODELS_PER_RUN,
    TRAINING_SCHEMA_VERSION,
    TrainingProfile,
)
from app.ml_engine.training.exceptions import (
    ModelDependencyError,
    TrainingConfigError,
)
from app.ml_engine.training.registry import HyperparameterSpec, ModelRegistry, ModelSpec

BaselineStrategy = Literal["most_frequent", "prior", "stratified", "uniform"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CandidateModelConfig(_StrictModel):
    """User-supplied candidate algorithm selection and optional hyperparameter overrides."""

    model_id: str = Field(..., min_length=1, max_length=64)
    label: str | None = Field(default=None, min_length=1, max_length=120)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    random_state: int | None = Field(default=None, ge=0, le=2_147_483_647)

    @field_validator("model_id")
    @classmethod
    def _clean_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(ch in cleaned for ch in (".", "/", "\\", " ", ";", ":")):
            raise ValueError("Invalid model identifier format.")
        return cleaned


class TrainingRunConfig(_StrictModel):
    """Validated training run request configuration."""

    schema_version: str = TRAINING_SCHEMA_VERSION
    name: str = Field(default="Classification Training Run", min_length=1, max_length=120)
    profile: TrainingProfile = TrainingProfile.BALANCED
    include_baseline: bool = True
    baseline_strategy: BaselineStrategy = "most_frequent"
    candidates: list[CandidateModelConfig] = Field(default_factory=list)
    max_training_duration_seconds: int | None = Field(default=None, ge=10, le=7200)
    max_cpu_workers: int | None = Field(default=None, ge=1, le=16)
    random_state: int | None = Field(default=None, ge=0, le=2_147_483_647)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Training run name cannot be empty.")
        return cleaned


@dataclass(frozen=True)
class ResolvedCandidateConfig:
    """Validated, normalized candidate model ready for safe estimator instantiation."""

    model_id: str
    display_name: str
    label: str
    is_baseline: bool
    hyperparameters: dict[str, Any]
    random_state: int
    warnings: tuple[str, ...]


def _validate_single_param(spec: HyperparameterSpec, value: Any, model_id: str) -> Any:
    if value is None:
        if spec.nullable or None in spec.choices:
            return None
        raise TrainingConfigError(f"Hyperparameter '{spec.name}' for '{model_id}' cannot be null.")

    ptype = spec.param_type
    if ptype == "bool":
        if not isinstance(value, bool):
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be a boolean."
            )
        return value

    if ptype in ("int", "int_or_none"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be an integer."
            )
        if spec.min_value is not None and value < spec.min_value:
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be >= {spec.min_value}."
            )
        if spec.max_value is not None and value > spec.max_value:
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be <= {spec.max_value}."
            )
        return value

    if ptype == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be a finite number."
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be finite (not NaN/Inf)."
            )
        if spec.min_value is not None and fval < float(spec.min_value):
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be >= {spec.min_value}."
            )
        if spec.max_value is not None and fval > float(spec.max_value):
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be <= {spec.max_value}."
            )
        return fval

    if ptype == "choice":
        if value not in spec.choices:
            allowed = ", ".join(repr(c) for c in spec.choices)
            raise TrainingConfigError(
                f"Hyperparameter '{spec.name}' for '{model_id}' must be one of: {allowed}."
            )
        return value

    raise TrainingConfigError(f"Unsupported hyperparameter type '{ptype}' for '{spec.name}'.")


def validate_candidate_config(
    candidate: CandidateModelConfig,
    *,
    problem_type: str,
    default_random_state: int = 42,
    primary_metric: str | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> ResolvedCandidateConfig:
    """Validate one candidate model configuration against the authoritative registry."""
    spec: ModelSpec = registry.get(candidate.model_id)

    if problem_type not in spec.supported_problem_types:
        raise TrainingConfigError(
            f"Model '{spec.id}' does not support problem type '{problem_type}'."
        )

    if not spec.is_available():
        raise ModelDependencyError(
            spec.dependency_note()
            or f"Model '{spec.id}' requires an optional dependency that is not installed."
        )

    allowed_specs = {hp.name: hp for hp in spec.hyperparameters}
    normalized: dict[str, Any] = spec.default_hyperparameters()
    warnings: list[str] = []

    for key, raw_val in candidate.hyperparameters.items():
        if key not in allowed_specs:
            raise TrainingConfigError(f"Unsupported hyperparameter '{key}' for model '{spec.id}'.")
        normalized[key] = _validate_single_param(allowed_specs[key], raw_val, spec.id)

    # Cross-parameter & task-specific validations.
    if spec.id == "svc" and not normalized.get("probability", True):
        if primary_metric in ("roc_auc", "pr_auc", "log_loss"):
            warnings.append(
                "SVC has probability=False while a probability-based primary metric is selected; "
                "probability-only metrics like log_loss will be unavailable."
            )

    if spec.id == "logistic_regression" and normalized.get("solver") == "liblinear":
        if problem_type == "multiclass_classification":
            warnings.append(
                "LogisticRegression solver 'liblinear' uses one-vs-rest for multiclass; "
                "'lbfgs' is recommended for multinomial probabilities."
            )

    seed = candidate.random_state if candidate.random_state is not None else default_random_state
    return ResolvedCandidateConfig(
        model_id=spec.id,
        display_name=spec.display_name,
        label=candidate.label or spec.display_name,
        is_baseline=spec.is_baseline,
        hyperparameters=normalized,
        random_state=seed,
        warnings=tuple(warnings),
    )


def resolve_training_candidates(
    run_config: TrainingRunConfig,
    *,
    problem_type: str,
    default_random_state: int = 42,
    max_candidate_models: int = MAX_CANDIDATE_MODELS_PER_RUN,
    primary_metric: str | None = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> list[ResolvedCandidateConfig]:
    """Resolve and validate the ordered candidate list for a classification training run."""
    cap = min(max(1, max_candidate_models), MAX_CANDIDATE_MODELS_PER_RUN)
    seed = run_config.random_state if run_config.random_state is not None else default_random_state

    raw_candidates: list[CandidateModelConfig] = list(run_config.candidates)
    if not raw_candidates:
        if run_config.profile == TrainingProfile.CUSTOM:
            raise TrainingConfigError(
                "Custom training profile requires at least one explicitly selected model."
            )
        profile_ids = registry.list_profile_model_ids(
            run_config.profile.value,
            task_family="classification",
            available_only=True,
            include_baseline=False,
        )
        raw_candidates = [CandidateModelConfig(model_id=mid) for mid in profile_ids]

    # Ensure baseline DummyClassifier is included if requested (and placed first for clarity).
    has_baseline = any(c.model_id == "dummy_classifier" for c in raw_candidates)
    if run_config.include_baseline and not has_baseline:
        baseline_cfg = CandidateModelConfig(
            model_id="dummy_classifier",
            label=f"Baseline ({run_config.baseline_strategy})",
            hyperparameters={"strategy": run_config.baseline_strategy},
            random_state=seed,
        )
        # Reserve 1 slot for baseline when trimming profile defaults.
        if not run_config.candidates and len(raw_candidates) >= cap:
            raw_candidates = raw_candidates[: max(0, cap - 1)]
        raw_candidates = [baseline_cfg, *raw_candidates]
    elif not run_config.candidates and len(raw_candidates) > cap:
        raw_candidates = raw_candidates[:cap]

    if len(raw_candidates) > cap:
        raise TrainingConfigError(
            f"Selected {len(raw_candidates)} candidate models, exceeding the configured limit ({cap})."
        )

    if not raw_candidates:
        raise TrainingConfigError("At least one candidate classification model must be selected.")

    resolved = [
        validate_candidate_config(
            cand,
            problem_type=problem_type,
            default_random_state=seed,
            primary_metric=primary_metric,
            registry=registry,
        )
        for cand in raw_candidates
    ]
    return resolved
