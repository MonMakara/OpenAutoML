"""Step 2 tests: Authoritative hyperparameter search space registry & conditional validation."""

import pytest

from app.ml_engine.optimization.exceptions import SearchSpaceError
from app.ml_engine.optimization.search_spaces import (
    apply_search_space_override,
    canonicalize_hyperparameters,
    count_grid_combinations,
    get_model_search_space,
    list_model_search_spaces,
)
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.exceptions import ModelDependencyError


def test_every_core_non_baseline_model_has_valid_search_space() -> None:
    cls_spaces = list_model_search_spaces(task_family="classification", available_only=True)
    reg_spaces = list_model_search_spaces(task_family="regression", available_only=True)

    # 10 non-baseline core classifiers + 13 non-baseline core regressors
    assert len(cls_spaces) == 10
    assert len(reg_spaces) == 13

    for space in [*cls_spaces, *reg_spaces]:
        model_spec = DEFAULT_MODEL_REGISTRY.get(space.model_id)
        hp_names = {h.name for h in model_spec.hyperparameters}
        assert len(space.params) >= 1
        for p in space.params:
            assert p.name in hp_names, f"{p.name} missing from ModelSpec for {space.model_id}"
        assert count_grid_combinations(space) >= 1


def test_optional_unavailable_models_gate_search_space_exposure() -> None:
    xgb_space = get_model_search_space("xgb_classifier", require_available=False)
    assert xgb_space.available is False
    assert xgb_space.params == ()
    assert xgb_space.dependency_note is not None

    with pytest.raises(ModelDependencyError):
        get_model_search_space("xgb_regressor", require_available=True)

    with pytest.raises(SearchSpaceError, match="Baseline"):
        get_model_search_space("dummy_classifier")


def test_conditional_gamma_reduces_grid_combinations_for_linear_kernel() -> None:
    # SVC default grid: C (3) * [kernel='rbf' * gamma (2) + kernel='linear' * (1)] = 3 * 3 = 9
    svc_space = get_model_search_space("svc")
    assert count_grid_combinations(svc_space) == 9

    # Canonicalizing linear kernel drops unused gamma
    canon = canonicalize_hyperparameters(
        "svc", {"C": 1.0, "kernel": "linear", "gamma": "auto"}, svc_space
    )
    assert "gamma" not in canon
    assert canon == {"C": 1.0, "kernel": "linear"}

    # SVR default grid: C (3) * epsilon (3) * [rbf*2 + linear*1] = 27
    svr_space = get_model_search_space("svr")
    assert count_grid_combinations(svr_space) == 27


def test_search_space_override_validation_rejects_out_of_bounds_and_invalid_log() -> None:
    # Valid override
    ov = apply_search_space_override(
        "ridge_regressor",
        {
            "alpha": {
                "enabled": True,
                "distribution": "log",
                "low": 0.01,
                "high": 100.0,
                "grid_values": [0.1, 1.0, 10.0],
            }
        },
    )
    assert count_grid_combinations(ov) == 3

    # Reject unknown param
    with pytest.raises(SearchSpaceError, match="Unknown"):
        apply_search_space_override("ridge_regressor", {"eval_expr": {"enabled": True}})

    # Reject log distribution with low <= 0
    with pytest.raises(SearchSpaceError, match="requires low > 0"):
        apply_search_space_override(
            "huber_regressor",
            {"alpha": {"enabled": True, "distribution": "log", "low": 0.0, "high": 1.0}},
        )

    # Reject out-of-bounds parameter exceeding ModelSpec max_value
    with pytest.raises(SearchSpaceError, match="exceeds permitted maximum"):
        apply_search_space_override(
            "random_forest_classifier",
            {"n_estimators": {"enabled": True, "distribution": "linear", "low": 10, "high": 99999}},
        )
