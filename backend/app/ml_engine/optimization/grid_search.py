"""Bounded, lazy, deterministic Grid Search generator respecting conditional parameters."""

from collections.abc import Iterator
import json
from typing import Any

from app.ml_engine.optimization.common import HARD_MAX_GRID_COMBINATIONS
from app.ml_engine.optimization.exceptions import BudgetExceededError
from app.ml_engine.optimization.search_spaces import (
    ModelSearchSpace,
    _values_for_grid_param,
    canonicalize_hyperparameters,
    count_grid_combinations,
    is_param_active,
)


def param_signature(model_id: str, params: dict[str, Any]) -> str:
    """Deterministic canonical key used for deduplication across finite/random search."""
    return f"{model_id}:{json.dumps(params, sort_keys=True, separators=(',', ':'))}"


def iter_grid_combinations(
    space: ModelSearchSpace,
    *,
    max_combinations: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Lazily yield valid, canonical hyperparameter dicts in deterministic order."""
    enabled = [p for p in space.params if p.enabled_by_default]
    if not enabled:
        yield {}
        return

    unconditional = [p for p in enabled if not p.conditional_on]
    conditional = [p for p in enabled if p.conditional_on]
    ordered = [*unconditional, *conditional]

    yielded = 0
    seen: set[str] = set()

    def _walk(idx: int, current: dict[str, Any]) -> Iterator[dict[str, Any]]:
        nonlocal yielded
        if max_combinations is not None and yielded >= max_combinations:
            return
        if idx == len(ordered):
            canon = canonicalize_hyperparameters(space.model_id, current, space)
            sig = param_signature(space.model_id, canon)
            if sig not in seen:
                seen.add(sig)
                yielded += 1
                yield canon
            return

        param = ordered[idx]
        if not is_param_active(param, current):
            yield from _walk(idx + 1, current)
            return

        for val in _values_for_grid_param(param):
            if max_combinations is not None and yielded >= max_combinations:
                return
            current[param.name] = val
            yield from _walk(idx + 1, current)
        current.pop(param.name, None)

    yield from _walk(0, {})


def plan_grid_search(
    spaces: dict[str, ModelSearchSpace],
    *,
    max_grid_combinations: int = HARD_MAX_GRID_COMBINATIONS,
    max_trials_per_model: int | None = None,
    max_trials_total: int | None = None,
) -> tuple[int, Iterator[tuple[str, dict[str, Any]]]]:
    """Count exact valid grid combinations upfront and return a lazy bounded iterator."""
    cap = min(int(max_grid_combinations), HARD_MAX_GRID_COMBINATIONS)
    total_valid = 0
    for space in spaces.values():
        c = count_grid_combinations(space, max_cap=cap + 1)
        if max_trials_per_model is not None:
            c = min(c, int(max_trials_per_model))
        total_valid += c
        if total_valid > cap:
            raise BudgetExceededError(
                f"Grid Search combination count exceeds limit ({cap}). "
                "Reduce parameter grid values or switch to Random Search."
            )

    effective_total = (
        min(total_valid, int(max_trials_total)) if max_trials_total is not None else total_valid
    )

    def _generator() -> Iterator[tuple[str, dict[str, Any]]]:
        emitted = 0
        for model_id, space in spaces.items():
            per_model_limit = max_trials_per_model
            for combo in iter_grid_combinations(space, max_combinations=per_model_limit):
                if emitted >= effective_total:
                    return
                emitted += 1
                yield model_id, combo

    return effective_total, _generator()
