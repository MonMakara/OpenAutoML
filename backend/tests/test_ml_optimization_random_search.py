"""Step 5 tests: Reproducible Random Search sampling, conditional rules, and finite dedup."""

from app.ml_engine.optimization.random_search import generate_random_search_trials
from app.ml_engine.optimization.search_spaces import get_model_search_space


def test_random_search_is_reproducible_and_respects_conditional_spaces() -> None:
    spaces = {
        "svc": get_model_search_space("svc"),
        "random_forest_classifier": get_model_search_space("random_forest_classifier"),
    }
    t1 = generate_random_search_trials(
        spaces, max_trials=16, max_trials_per_model=10, random_state=123
    )
    t2 = generate_random_search_trials(
        spaces, max_trials=16, max_trials_per_model=10, random_state=123
    )
    assert t1 == t2
    assert len(t1) == 16

    for mid, params in t1:
        if mid == "svc":
            assert 0.05 <= params["C"] <= 50.0
            if params["kernel"] == "linear":
                assert "gamma" not in params
            else:
                assert params["gamma"] in ("scale", "auto")


def test_random_search_deduplicates_small_finite_space_without_looping() -> None:
    # linear_regression default enabled space has only fit_intercept in {True, False} -> 2 unique configs
    spaces = {"linear_regression": get_model_search_space("linear_regression")}
    trials = generate_random_search_trials(
        spaces, max_trials=20, max_trials_per_model=20, random_state=7
    )
    assert len(trials) == 2
    vals = {p["fit_intercept"] for _, p in trials}
    assert vals == {True, False}
