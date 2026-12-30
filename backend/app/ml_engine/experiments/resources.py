"""Validated training resource profiles and soft budget configuration for future training."""

import os
from typing import Any

from app.ml_engine.experiments.common import ExperimentConfigError
from app.ml_engine.experiments.config import ResourceConfig

RESOURCE_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "id": "fast",
        "label": "Fast (Quick Iteration)",
        "description": "Short training duration target and compact candidate set for rapid exploratory checks.",
        "defaults": {
            "profile": "fast",
            "max_training_duration_seconds": 120,
            "max_cpu_workers": 2,
            "memory_budget_mb": 1024,
            "max_candidate_models": 3,
            "deterministic_mode": True,
        },
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced (Recommended Default)",
        "description": "Evaluates the standard candidate suite with moderate local CPU and time budgets.",
        "defaults": {
            "profile": "balanced",
            "max_training_duration_seconds": 300,
            "max_cpu_workers": 2,
            "memory_budget_mb": 2048,
            "max_candidate_models": 5,
            "deterministic_mode": True,
        },
    },
    "thorough": {
        "id": "thorough",
        "label": "Thorough (Extended Local Search)",
        "description": "Allows broader candidate evaluation and longer local duration targets.",
        "defaults": {
            "profile": "thorough",
            "max_training_duration_seconds": 900,
            "max_cpu_workers": 4,
            "memory_budget_mb": 4096,
            "max_candidate_models": 10,
            "deterministic_mode": True,
        },
    },
}

RESOURCE_ENFORCEMENT_DISCLAIMER = (
    "Duration targets and memory budgets are local execution guidelines for future training "
    "workers, not guaranteed wall-clock runtimes or OS-level hard memory limits. Actual runtime "
    "depends on dataset size, preprocessing expansion, CV folds, and host hardware."
)


def build_resource_profile(profile_name: str) -> ResourceConfig:
    """Construct a validated ResourceConfig from a named profile."""
    spec = RESOURCE_PROFILES.get(profile_name)
    if spec is None:
        raise ExperimentConfigError(
            f"Unknown resource profile '{profile_name}'. Choose from: {', '.join(RESOURCE_PROFILES)}."
        )
    return ResourceConfig(**spec["defaults"])


def validate_resource_config(resource_config: ResourceConfig) -> dict[str, Any]:
    """Validate local resource settings and emit honest hardware/enforcement advisories."""
    warnings: list[dict[str, Any]] = []
    cpu_count = os.cpu_count() or 1

    if resource_config.max_cpu_workers > cpu_count:
        warnings.append(
            {
                "code": "WORKERS_EXCEED_HOST_CPUS",
                "message": (
                    f"Configured max_cpu_workers ({resource_config.max_cpu_workers}) exceeds "
                    f"detected host CPU count ({cpu_count}); future workers will cap concurrency safely."
                ),
            }
        )

    if resource_config.memory_budget_mb < 512:
        warnings.append(
            {
                "code": "LOW_MEMORY_BUDGET",
                "message": (
                    f"Soft memory budget ({resource_config.memory_budget_mb} MB) is very tight "
                    "for tabular feature engineering and ensemble training."
                ),
            }
        )

    if not resource_config.deterministic_mode:
        warnings.append(
            {
                "code": "NON_DETERMINISTIC_MODE",
                "message": "Disabling deterministic_mode may reduce exact run-to-run reproducibility.",
            }
        )

    return {
        "valid": True,
        "profile": resource_config.profile,
        "settings": resource_config.model_dump(mode="json"),
        "warnings": warnings,
        "disclaimer": RESOURCE_ENFORCEMENT_DISCLAIMER,
    }
