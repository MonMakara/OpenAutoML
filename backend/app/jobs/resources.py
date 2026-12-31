"""Centralized execution resource configuration, reservations & anti-nested-parallelism (Step 8)."""

from dataclasses import dataclass, field
import os
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.jobs.models import JobResourceSpec, JobType


def _default_local_concurrency() -> int:
    cpus = os.cpu_count() or 2
    return max(1, min(2, cpus))


def _default_local_cpu_workers() -> int:
    cpus = os.cpu_count() or 2
    return max(1, min(4, max(2, cpus // 2)))


class ExecutionResourceLimits(BaseModel):
    """Validated local execution limits distinguishing hard-enforced vs soft-advisory controls."""

    model_config = ConfigDict(extra="forbid")

    # Hard-enforced execution limits
    max_concurrent_jobs: int = Field(default_factory=_default_local_concurrency, ge=1, le=8)
    max_cpu_workers: int = Field(default_factory=_default_local_cpu_workers, ge=1, le=16)
    blas_threads_per_worker: int = Field(default=1, ge=1, le=4)
    max_queued_jobs: int = Field(default=100, ge=1, le=1000)
    default_job_timeout_seconds: int = Field(default=1800, ge=10, le=14_400)
    default_queue_timeout_seconds: int = Field(default=3600, ge=10, le=86_400)
    default_heartbeat_timeout_seconds: int = Field(default=90, ge=5, le=3600)
    max_candidate_models: int = Field(default=25, ge=1, le=50)
    max_optimization_trials: int = Field(default=500, ge=1, le=500)
    max_explainability_samples: int = Field(default=500, ge=10, le=500)
    max_artifact_size_mb: int = Field(default=100, ge=1, le=1024)
    max_temporary_storage_mb: int = Field(default=256, ge=16, le=4096)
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

    # Soft advisory limits (explicitly NOT OS-enforced cgroup hard limits)
    soft_memory_advisory_mb: int = Field(default=4096, ge=256, le=131_072)
    soft_cpu_advisory_percent: float = Field(default=85.0, ge=10.0, le=100.0)


@dataclass(frozen=True)
class ResourceReservation:
    job_id: str
    job_type: str
    cpu_workers: int
    blas_threads: int
    estimated_memory_mb: int


@dataclass
class ResourceManager:
    """Tracks configured limits, active reservations, and anti-nested-parallelism budgets."""

    limits: ExecutionResourceLimits = field(default_factory=ExecutionResourceLimits)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _reservations: dict[str, ResourceReservation] = field(default_factory=dict, repr=False)

    def update_limits(self, new_limits: ExecutionResourceLimits) -> None:
        with self._lock:
            self.limits = new_limits

    def build_anti_nested_parallelism_env(
        self, *, requested_blas_threads: int | None = None
    ) -> dict[str, str]:
        """Compute thread caps preventing oversubscription across BLAS, CV, and estimators."""
        cap = min(
            int(requested_blas_threads or self.limits.blas_threads_per_worker),
            self.limits.blas_threads_per_worker,
        )
        cap_str = str(max(1, cap))
        return {
            "OMP_NUM_THREADS": cap_str,
            "OPENBLAS_NUM_THREADS": cap_str,
            "MKL_NUM_THREADS": cap_str,
            "NUMEXPR_NUM_THREADS": cap_str,
            "VECLIB_MAXIMUM_THREADS": cap_str,
        }

    def clamp_job_resource_spec(self, spec: JobResourceSpec) -> JobResourceSpec:
        """Clamp a requested per-job resource spec strictly within global hard limits."""
        return JobResourceSpec(
            cpu_workers=min(spec.cpu_workers, self.limits.max_cpu_workers),
            blas_threads=min(spec.blas_threads, self.limits.blas_threads_per_worker),
            timeout_seconds=min(spec.timeout_seconds, self.limits.default_job_timeout_seconds * 4),
            queue_timeout_seconds=min(
                spec.queue_timeout_seconds, self.limits.default_queue_timeout_seconds * 4
            ),
            heartbeat_timeout_seconds=spec.heartbeat_timeout_seconds,
            max_retries=spec.max_retries,
            estimated_memory_mb=min(spec.estimated_memory_mb, self.limits.soft_memory_advisory_mb),
        )

    def can_accommodate(self, job_type: str, spec: JobResourceSpec) -> tuple[bool, str | None]:
        with self._lock:
            active_total = len(self._reservations)
            if active_total >= self.limits.max_concurrent_jobs:
                return (
                    False,
                    f"Global concurrency limit reached ({active_total}/"
                    f"{self.limits.max_concurrent_jobs}).",
                )
            type_cap = int(self.limits.per_type_limits.get(job_type, 1))
            active_type = sum(1 for r in self._reservations.values() if r.job_type == job_type)
            if active_type >= type_cap:
                return (
                    False,
                    f"Per-type limit for '{job_type}' reached ({active_type}/{type_cap}).",
                )
            used_cpus = sum(r.cpu_workers for r in self._reservations.values())
            if active_total > 0 and (used_cpus + spec.cpu_workers) > self.limits.max_cpu_workers:
                return (
                    False,
                    f"CPU worker budget reached ({used_cpus}/{self.limits.max_cpu_workers}).",
                )
            return True, None

    def reserve(self, job_id: str, job_type: str, spec: JobResourceSpec) -> ResourceReservation:
        clamped = self.clamp_job_resource_spec(spec)
        res = ResourceReservation(
            job_id=job_id,
            job_type=job_type,
            cpu_workers=clamped.cpu_workers,
            blas_threads=clamped.blas_threads,
            estimated_memory_mb=clamped.estimated_memory_mb,
        )
        with self._lock:
            self._reservations[job_id] = res
        return res

    def release(self, job_id: str) -> bool:
        with self._lock:
            return self._reservations.pop(job_id, None) is not None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            res_list = list(self._reservations.values())
            reserved_cpus = sum(r.cpu_workers for r in res_list)
            reserved_mem = sum(r.estimated_memory_mb for r in res_list)
            return {
                "logical_cpu_count": os.cpu_count() or 1,
                "hard_enforced_limits": {
                    "max_concurrent_jobs": self.limits.max_concurrent_jobs,
                    "max_cpu_workers": self.limits.max_cpu_workers,
                    "blas_threads_per_worker": self.limits.blas_threads_per_worker,
                    "max_queued_jobs": self.limits.max_queued_jobs,
                    "default_job_timeout_seconds": self.limits.default_job_timeout_seconds,
                    "default_queue_timeout_seconds": self.limits.default_queue_timeout_seconds,
                    "default_heartbeat_timeout_seconds": (
                        self.limits.default_heartbeat_timeout_seconds
                    ),
                    "max_candidate_models": self.limits.max_candidate_models,
                    "max_optimization_trials": self.limits.max_optimization_trials,
                    "max_explainability_samples": self.limits.max_explainability_samples,
                    "max_artifact_size_mb": self.limits.max_artifact_size_mb,
                    "max_temporary_storage_mb": self.limits.max_temporary_storage_mb,
                    "per_type_limits": dict(self.limits.per_type_limits),
                },
                "soft_advisory_limits": {
                    "soft_memory_advisory_mb": self.limits.soft_memory_advisory_mb,
                    "soft_cpu_advisory_percent": self.limits.soft_cpu_advisory_percent,
                    "enforcement_note": (
                        "Memory and CPU percentage thresholds are soft advisory indicators only; "
                        "OpenAutoML does not claim OS cgroup hard memory enforcement on local hosts."
                    ),
                },
                "configured_reservations": {
                    "active_reserved_jobs": len(res_list),
                    "reserved_cpu_workers": reserved_cpus,
                    "estimated_reserved_memory_mb": reserved_mem,
                },
            }
