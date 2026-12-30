"""Step 4 tests: Bounded lazy Grid Search combination counting, conditional skipping, and limits."""

import pytest

from app.ml_engine.optimization.exceptions import BudgetExceededError
from app.ml_engine.optimization.grid_search import iter_grid_combinations, plan_grid_search
from app.ml_engine.optimization.search_spaces import get_model_search_space


def test_grid_search_yields_exact_conditional_combinations_deterministically() -> None:
    svc_space = get_model_search_space("svc")
    # C (3) * [rbf * gamma(2) + linear * 1] = 9 valid combinations
    combos1 = list(iter_grid_combinations(svc_space))
    combos2 = list(iter_grid_combinations(svc_space))
    assert len(combos1) == 9
    assert combos1 == combos2

    linear_combos = [c for c in combos1 if c["kernel"] == "linear"]
    rbf_combos = [c for c in combos1 if c["kernel"] == "rbf"]
    assert len(linear_combos) == 3
    assert all("gamma" not in c for c in linear_combos)
    assert len(rbf_combos) == 6
    assert all(c["gamma"] in ("scale", "auto") for c in rbf_combos)


def test_plan_grid_search_enforces_budget_and_per_model_caps() -> None:
    spaces = {
        "ridge_regressor": get_model_search_space("ridge_regressor"),  # 5 combos
        "lasso_regressor": get_model_search_space("lasso_regressor"),  # 5 combos
    }
    total, gen = plan_grid_search(spaces, max_grid_combinations=20)
    assert total == 10
    items = list(gen)
    assert len(items) == 10
    assert items[0][0] == "ridge_regressor"
    assert items[-1][0] == "lasso_regressor"

    # Rejects when exceeding max_grid_combinations
    with pytest.raises(BudgetExceededError, match="exceeds limit"):
        plan_grid_search(spaces, max_grid_combinations=8)
