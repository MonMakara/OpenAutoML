"""Validated, versioned ML experiment configuration and immutable snapshot schemas."""

from datetime import UTC, datetime
import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ml_engine.experiments.common import (
    DEFAULT_RANDOM_STATE,
    EXPERIMENT_SCHEMA_VERSION,
    MAX_ADDITIONAL_METRICS,
    MAX_CANDIDATE_MODELS,
    MAX_CPU_WORKERS,
    MAX_CV_FOLDS,
    MAX_CV_REPEATS,
    MAX_MEMORY_BUDGET_MB,
    MAX_TRAINING_DURATION_SECONDS,
    MIN_CV_FOLDS,
    MIN_CV_REPEATS,
    MIN_MEMORY_BUDGET_MB,
    MIN_TRAINING_DURATION_SECONDS,
    ProblemType,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig

SplitMode = Literal["train_test", "train_validation_test"]
SplitStrategy = Literal["random", "stratified", "group", "chronological"]
CVStrategy = Literal[
    "kfold",
    "stratified_kfold",
    "repeated_kfold",
    "repeated_stratified_kfold",
    "group_kfold",
    "stratified_group_kfold",
    "time_series_split",
]
AveragingMethod = Literal["binary", "macro", "micro", "weighted"]
ImbalanceStrategy = Literal[
    "none",
    "class_weight",
    "random_oversampling",
    "random_undersampling",
    "smote",
]
ResourceProfile = Literal["fast", "balanced", "thorough", "custom"]
MissingTargetPolicy = Literal["error", "drop_rows"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SplitConfig(_StrictModel):
    mode: SplitMode = "train_test"
    strategy: SplitStrategy = "random"
    train_size: float = Field(default=0.8, gt=0.05, lt=0.95)
    validation_size: float = Field(default=0.0, ge=0.0, lt=0.5)
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    shuffle: bool = True
    random_state: int = Field(default=DEFAULT_RANDOM_STATE, ge=0, le=2_147_483_647)
    group_column: str | None = Field(default=None, min_length=1, max_length=256)
    time_column: str | None = Field(default=None, min_length=1, max_length=256)
    temporal_gap: int = Field(default=0, ge=0, le=100_000)
    include_split_columns_as_features: bool = False

    @model_validator(mode="after")
    def validate_split_invariants(self) -> "SplitConfig":
        if self.mode == "train_test":
            if self.validation_size != 0.0:
                raise ValueError("train_test mode requires validation_size == 0.0.")
            total = self.train_size + self.test_size
        else:
            if self.validation_size <= 0.0:
                raise ValueError("train_validation_test mode requires validation_size > 0.0.")
            total = self.train_size + self.validation_size + self.test_size

        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Split proportions must sum to 1.0, got {round(total, 6)}.")

        if self.strategy == "group" and not self.group_column:
            raise ValueError("Group splitting requires a 'group_column'.")
        if self.strategy == "chronological":
            if not self.time_column:
                raise ValueError("Chronological splitting requires a 'time_column'.")
            if self.shuffle:
                raise ValueError("Chronological splitting cannot use shuffle=True.")
        return self


class CrossValidationConfig(_StrictModel):
    enabled: bool = True
    strategy: CVStrategy = "kfold"
    n_splits: int = Field(default=5, ge=MIN_CV_FOLDS, le=MAX_CV_FOLDS)
    n_repeats: int = Field(default=1, ge=MIN_CV_REPEATS, le=MAX_CV_REPEATS)
    shuffle: bool = True
    random_state: int | None = Field(default=DEFAULT_RANDOM_STATE, ge=0, le=2_147_483_647)
    gap: int = Field(default=0, ge=0, le=100_000)

    @model_validator(mode="after")
    def validate_cv_params(self) -> "CrossValidationConfig":
        is_repeated = self.strategy in ("repeated_kfold", "repeated_stratified_kfold")
        if not is_repeated and self.n_repeats != 1:
            raise ValueError("n_repeats > 1 is only valid for repeated CV strategies.")
        if self.strategy == "time_series_split" and self.shuffle:
            raise ValueError("time_series_split cannot use shuffle=True.")
        if self.strategy != "time_series_split" and self.gap != 0:
            raise ValueError("gap > 0 is only supported for time_series_split.")
        return self


class MetricsConfig(_StrictModel):
    primary_metric: str = Field(default="f1", min_length=1, max_length=64)
    additional_metrics: list[str] = Field(default_factory=list, max_length=MAX_ADDITIONAL_METRICS)
    averaging: AveragingMethod | None = None
    positive_label: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def deduplicate_additional(self) -> "MetricsConfig":
        deduped = [m for m in dict.fromkeys(self.additional_metrics) if m != self.primary_metric]
        self.additional_metrics = deduped
        return self


class ClassImbalanceConfig(_StrictModel):
    strategy: ImbalanceStrategy = "none"
    sampling_strategy: str | float = "auto"
    k_neighbors: int = Field(default=5, ge=1, le=20)

    @field_validator("sampling_strategy")
    @classmethod
    def validate_sampling_strategy(cls, value: str | float) -> str | float:
        if isinstance(value, str):
            if value not in ("auto", "minority", "not majority", "all"):
                raise ValueError(
                    "String sampling_strategy must be one of: auto, minority, not majority, all."
                )
            return value
        if not (0.1 <= float(value) <= 1.0):
            raise ValueError("Float sampling_strategy must be between 0.1 and 1.0.")
        return float(value)


class ResourceConfig(_StrictModel):
    profile: ResourceProfile = "balanced"
    max_training_duration_seconds: int = Field(
        default=300,
        ge=MIN_TRAINING_DURATION_SECONDS,
        le=MAX_TRAINING_DURATION_SECONDS,
    )
    max_cpu_workers: int = Field(default=2, ge=1, le=MAX_CPU_WORKERS)
    memory_budget_mb: int = Field(
        default=2048,
        ge=MIN_MEMORY_BUDGET_MB,
        le=MAX_MEMORY_BUDGET_MB,
    )
    max_candidate_models: int = Field(default=5, ge=1, le=MAX_CANDIDATE_MODELS)
    deterministic_mode: bool = True


class ExperimentConfig(_StrictModel):
    """Declarative, versioned ML experiment configuration (distinct from training runs)."""

    schema_version: str = Field(default=EXPERIMENT_SCHEMA_VERSION, max_length=16)
    name: str = Field(default="Untitled Experiment", min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    dataset_id: str | None = Field(default=None, max_length=64)
    dataset_checksum: str | None = Field(default=None, max_length=128)
    target_column: str = Field(..., min_length=1, max_length=256)
    problem_type: ProblemType
    missing_target_policy: MissingTargetPolicy = "error"
    selected_features: list[str] = Field(default_factory=list, max_length=500)
    excluded_features: list[str] = Field(default_factory=list, max_length=500)
    preprocessing_config_id: str | None = Field(default=None, max_length=64)
    preprocessing_config_version: int | None = Field(default=None, ge=1)
    preprocessing_config_snapshot: PreprocessingConfig | None = None
    split: SplitConfig = Field(default_factory=SplitConfig)
    cross_validation: CrossValidationConfig = Field(default_factory=CrossValidationConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    imbalance: ClassImbalanceConfig = Field(default_factory=ClassImbalanceConfig)
    resources: ResourceConfig = Field(default_factory=ResourceConfig)
    random_state: int = Field(default=DEFAULT_RANDOM_STATE, ge=0, le=2_147_483_647)
    version: int = Field(default=1, ge=1)
    created_at: str | None = None
    updated_at: str | None = None

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(cls, value: str) -> str:
        if value != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported experiment schema_version '{value}'; expected '{EXPERIMENT_SCHEMA_VERSION}'."
            )
        return value


class ExperimentSnapshotPayload(BaseModel):
    """Immutable frozen snapshot preserving experiment & preprocessing settings for reproducibility."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_schema_version: str = EXPERIMENT_SCHEMA_VERSION
    experiment_id: str
    experiment_version: int
    dataset_id: str
    dataset_checksum: str
    created_at: str
    experiment_config: ExperimentConfig
    preprocessing_config_snapshot: PreprocessingConfig | None = None
    split_id: str | None = None
    snapshot_sha256: str


def build_immutable_snapshot(
    *,
    experiment_id: str,
    experiment_version: int,
    dataset_id: str,
    dataset_checksum: str,
    experiment_config: ExperimentConfig,
    preprocessing_config_snapshot: PreprocessingConfig | None = None,
    split_id: str | None = None,
) -> ExperimentSnapshotPayload:
    """Create a checksummed immutable snapshot preserving config independent of later edits."""
    frozen_exp = experiment_config.model_copy(
        deep=True,
        update={
            "dataset_id": dataset_id,
            "dataset_checksum": dataset_checksum,
            "version": experiment_version,
            "preprocessing_config_snapshot": (
                preprocessing_config_snapshot.model_copy(deep=True)
                if preprocessing_config_snapshot is not None
                else experiment_config.preprocessing_config_snapshot
            ),
        },
    )
    canonical_body = {
        "experiment_id": experiment_id,
        "experiment_version": experiment_version,
        "dataset_id": dataset_id,
        "dataset_checksum": dataset_checksum,
        "experiment_config": frozen_exp.model_dump(mode="json"),
        "split_id": split_id,
    }
    digest = hashlib.sha256(
        json.dumps(canonical_body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return ExperimentSnapshotPayload(
        experiment_id=experiment_id,
        experiment_version=experiment_version,
        dataset_id=dataset_id,
        dataset_checksum=dataset_checksum,
        created_at=datetime.now(UTC).isoformat(),
        experiment_config=frozen_exp,
        preprocessing_config_snapshot=frozen_exp.preprocessing_config_snapshot,
        split_id=split_id,
        snapshot_sha256=digest,
    )
