"""Validated local execution settings with live-apply vs restart-required separation (Step 27)."""

from collections.abc import Callable
import json
import logging
from pathlib import Path
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.jobs.exceptions import JobConfigurationError
from app.jobs.models import JobType
from app.jobs.resources import ExecutionResourceLimits

logger = logging.getLogger(__name__)

LIVE_APPLY_FIELDS: tuple[str, ...] = (
    "max_concurrent_jobs",
    "max_cpu_workers",
    "blas_threads_per_worker",
    "max_queued_jobs",
    "default_job_timeout_seconds",
    "default_queue_timeout_seconds",
    "default_heartbeat_timeout_seconds",
    "log_retention_days",
    "event_retention_days",
    "polling_interval_ms",
    "soft_memory_advisory_mb",
    "soft_cpu_advisory_percent",
    "per_type_limits",
)

RESTART_REQUIRED_FIELDS: tuple[str, ...] = (
    "database_url",
    "storage_dir",
    "cors_origins",
)

LOCKED_SECURITY_CONTROLS: tuple[str, ...] = (
    "fixed_allowlisted_worker_modules",
    "no_shell_subprocess_execution",
    "sha256_model_artifact_integrity_verification",
    "held_out_test_explicit_confirmation_and_immutability",
    "storage_path_containment_and_log_redaction",
)


class LocalExecutionSettings(BaseModel):
    """Strictly validated local execution tuning settings (cannot disable security controls)."""

    model_config = ConfigDict(extra="forbid")

    max_concurrent_jobs: int = Field(default=2, ge=1, le=8)
    max_cpu_workers: int = Field(default=2, ge=1, le=16)
    blas_threads_per_worker: int = Field(default=1, ge=1, le=4)
    max_queued_jobs: int = Field(default=100, ge=1, le=1000)
    default_job_timeout_seconds: int = Field(default=1800, ge=10, le=14_400)
    default_queue_timeout_seconds: int = Field(default=3600, ge=10, le=86_400)
    default_heartbeat_timeout_seconds: int = Field(default=90, ge=5, le=3600)
    log_retention_days: int = Field(default=30, ge=1, le=365)
    event_retention_days: int = Field(default=30, ge=1, le=365)
    polling_interval_ms: int = Field(default=2500, ge=1000, le=30_000)
    soft_memory_advisory_mb: int = Field(default=4096, ge=256, le=131_072)
    soft_cpu_advisory_percent: float = Field(default=85.0, ge=10.0, le=100.0)
    per_type_limits: dict[str, int] = Field(
        default_factory=lambda: {
            JobType.TRAINING.value: 1,
            JobType.OPTIMIZATION.value: 1,
            JobType.EVALUATION.value: 2,
            JobType.EXPLAINABILITY.value: 2,
            JobType.REFIT.value: 1,
            JobType.REPORT_GENERATION.value: 2,
        }
    )

    @field_validator("per_type_limits")
    @classmethod
    def _validate_per_type_limits(cls, value: dict[str, int]) -> dict[str, int]:
        valid_keys = {jt.value for jt in JobType}
        cleaned: dict[str, int] = {}
        for k, v in value.items():
            if k not in valid_keys:
                raise ValueError(f"Unknown job type in per_type_limits: '{k}'.")
            iv = int(v)
            if iv < 1 or iv > 4:
                raise ValueError(f"per_type_limits['{k}'] must be between 1 and 4 (got {iv}).")
            cleaned[k] = iv
        return cleaned

    @model_validator(mode="after")
    def _validate_cross_bounds(self) -> "LocalExecutionSettings":
        if self.max_cpu_workers < self.max_concurrent_jobs:
            raise ValueError("max_cpu_workers must be >= max_concurrent_jobs.")
        return self


class ExecutionSettingsManager:
    """Persists and applies validated local execution settings dynamically at runtime."""

    def __init__(
        self,
        *,
        storage_dir: Path,
        initial_limits: ExecutionResourceLimits | None = None,
        on_apply: Callable[[LocalExecutionSettings], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._settings_file = storage_dir.resolve() / "temporary" / "execution_settings.json"
        self._on_apply = on_apply
        base_limits = initial_limits or ExecutionResourceLimits()
        self._current = LocalExecutionSettings(
            max_concurrent_jobs=base_limits.max_concurrent_jobs,
            max_cpu_workers=base_limits.max_cpu_workers,
            blas_threads_per_worker=base_limits.blas_threads_per_worker,
            max_queued_jobs=base_limits.max_queued_jobs,
            default_job_timeout_seconds=base_limits.default_job_timeout_seconds,
            default_queue_timeout_seconds=base_limits.default_queue_timeout_seconds,
            default_heartbeat_timeout_seconds=base_limits.default_heartbeat_timeout_seconds,
            soft_memory_advisory_mb=base_limits.soft_memory_advisory_mb,
            soft_cpu_advisory_percent=base_limits.soft_cpu_advisory_percent,
            per_type_limits=dict(base_limits.per_type_limits),
        )
        self._load_persisted_if_present()

    def _load_persisted_if_present(self) -> None:
        if not self._settings_file.is_file():
            return
        try:
            raw = json.loads(self._settings_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = self._current.model_dump()
                merged.update(raw)
                self._current = LocalExecutionSettings.model_validate(merged)
        except Exception:  # noqa: BLE001
            logger.warning(
                "Ignoring invalid persisted execution settings file; using safe defaults."
            )

    @property
    def current(self) -> LocalExecutionSettings:
        with self._lock:
            return self._current.model_copy(deep=True)

    def get_payload(self) -> dict[str, Any]:
        cfg = self.current
        return {
            "settings": cfg.model_dump(),
            "live_apply_fields": list(LIVE_APPLY_FIELDS),
            "restart_required_fields": list(RESTART_REQUIRED_FIELDS),
            "locked_security_controls": list(LOCKED_SECURITY_CONTROLS),
            "deployment_trust_model": (
                "Trusted local single-user workstation deployment. Settings tune local resource "
                "budgets only and cannot disable security or ML integrity controls."
            ),
        }

    def update(self, patch: dict[str, Any]) -> LocalExecutionSettings:
        if not isinstance(patch, dict) or not patch:
            raise JobConfigurationError("Settings update payload must be a non-empty object.")
        allowed_keys = set(LIVE_APPLY_FIELDS)
        unknown = sorted(set(patch.keys()) - allowed_keys)
        if unknown:
            raise JobConfigurationError(
                f"Rejected unsupported or locked setting(s): {', '.join(unknown)}. "
                "Security controls and restart-only infrastructure paths cannot be modified via API."
            )

        with self._lock:
            merged = self._current.model_dump()
            for key, value in patch.items():
                if key == "per_type_limits" and isinstance(value, dict):
                    merged_types = dict(merged["per_type_limits"])
                    merged_types.update(value)
                    merged["per_type_limits"] = merged_types
                else:
                    merged[key] = value
            try:
                validated = LocalExecutionSettings.model_validate(merged)
            except ValidationError as exc:
                raise JobConfigurationError(f"Invalid execution settings: {exc}") from exc

            self._current = validated
            try:
                self._settings_file.parent.mkdir(parents=True, exist_ok=True)
                self._settings_file.write_text(
                    json.dumps(validated.model_dump(), indent=2),
                    encoding="utf-8",
                )
            except OSError:
                logger.warning("Could not persist execution settings override file.")

        if self._on_apply is not None:
            self._on_apply(validated)
        return validated
