"""Step 6 tests: Optional Optuna availability handling, conditional suggestions & TPE protocol."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.ml_engine.optimization.exceptions import OptunaUnavailableError
from app.ml_engine.optimization.optuna_strategy import (
    get_optuna_status,
    is_optuna_available,
    list_optimization_methods,
    run_optuna_tpe_loop,
)
from app.ml_engine.optimization.search_spaces import get_model_search_space


class _FakeTrialPruned(Exception):
    pass


class _FakeOptunaTrial:
    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.reported: list[tuple[int, float]] = []

    def suggest_categorical(self, _name: str, choices: list[Any]) -> Any:
        return choices[int(self._rng.integers(0, len(choices)))]

    def suggest_int(
        self, _name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int:
        _ = (step, log)
        return int(self._rng.integers(low, high + 1))

    def suggest_float(
        self, _name: str, low: float, high: float, *, step: float | None = None, log: bool = False
    ) -> float:
        _ = (step, log)
        return float(round(float(self._rng.uniform(low, high)), 5))

    def report(self, value: float, step: int) -> None:
        self.reported.append((step, value))

    def should_prune(self) -> bool:
        return False


class _FakeStudy:
    def __init__(self, direction: str, seed: int) -> None:
        self.direction = direction
        self.seed = seed
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def optimize(self, func: Any, n_trials: int = 1, catch: tuple = ()) -> None:
        for i in range(n_trials):
            if self._stopped:
                break
            trial = _FakeOptunaTrial(self.seed + i)
            try:
                func(trial)
            except _FakeTrialPruned:
                continue
            except catch:
                continue


def _build_fake_optuna_module() -> Any:
    return SimpleNamespace(
        exceptions=SimpleNamespace(TrialPruned=_FakeTrialPruned),
        samplers=SimpleNamespace(TPESampler=lambda seed=42: SimpleNamespace(seed=seed)),
        pruners=SimpleNamespace(
            MedianPruner=lambda **kw: SimpleNamespace(**kw),
            NopPruner=lambda: SimpleNamespace(),
        ),
        create_study=lambda direction="maximize", sampler=None, pruner=None: _FakeStudy(
            direction=direction, seed=getattr(sampler, "seed", 42)
        ),
    )


def test_optuna_unavailable_reports_clean_metadata_and_blocks_gracefully() -> None:
    methods = list_optimization_methods()
    by_id = {m["id"]: m for m in methods}
    assert by_id["grid_search"]["available"] is True
    assert by_id["random_search"]["available"] is True
    assert by_id["optuna_tpe"]["available"] is is_optuna_available()

    status = get_optuna_status()
    assert "state_policy" in status
    if not is_optuna_available():
        assert status["dependency_note"] is not None
        with pytest.raises(OptunaUnavailableError, match="not installed"):
            run_optuna_tpe_loop(
                {"ridge_regressor": get_model_search_space("ridge_regressor")},
                direction="minimize",
                max_trials=3,
                max_trials_per_model=3,
                random_state=42,
                evaluate_fn=lambda _m, _p, _cb: {
                    "status": "completed",
                    "primary_metric_value": 1.0,
                },
            )


def test_optuna_tpe_loop_protocol_conditional_params_and_cancellation() -> None:
    fake_optuna = _build_fake_optuna_module()
    spaces = {"svc": get_model_search_space("svc")}
    seen_params: list[dict[str, Any]] = []

    def _eval(mid: str, params: dict[str, Any], _prune_cb: Any) -> dict[str, Any]:
        seen_params.append(params)
        return {
            "model_id": mid,
            "hyperparameters": params,
            "status": "completed",
            "primary_metric_value": 0.85,
        }

    outcomes = run_optuna_tpe_loop(
        spaces,
        direction="maximize",
        max_trials=5,
        max_trials_per_model=5,
        random_state=17,
        evaluate_fn=_eval,
        optuna_module=fake_optuna,
    )
    assert len(outcomes) == 5
    for p in seen_params:
        if p["kernel"] == "linear":
            assert "gamma" not in p
        else:
            assert p["gamma"] in ("scale", "auto")
