"""Tests for training resource profiles and local budget validation."""

import pytest

from app.ml_engine.experiments.common import ExperimentConfigError
from app.ml_engine.experiments.config import ResourceConfig
from app.ml_engine.experiments.resources import (
    RESOURCE_PROFILES,
    build_resource_profile,
    validate_resource_config,
)


def test_resource_profiles_and_honest_validation_warnings() -> None:
    for name in ("fast", "balanced", "thorough"):
        cfg = build_resource_profile(name)
        assert cfg.profile == name
        assert name in RESOURCE_PROFILES

    with pytest.raises(ExperimentConfigError):
        build_resource_profile("distributed_gpu_cluster")

    tight = ResourceConfig(
        profile="custom",
        max_training_duration_seconds=60,
        max_cpu_workers=16,
        memory_budget_mb=256,
        max_candidate_models=3,
        deterministic_mode=False,
    )
    res = validate_resource_config(tight)
    assert res["valid"] is True
    codes = {w["code"] for w in res["warnings"]}
    assert "LOW_MEMORY_BUDGET" in codes
    assert "NON_DETERMINISTIC_MODE" in codes
    assert "soft" in res["disclaimer"].lower() or "not guaranteed" in res["disclaimer"].lower()
