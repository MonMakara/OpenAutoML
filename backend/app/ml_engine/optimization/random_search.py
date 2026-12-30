"""Reproducible Random Search sampler supporting continuous, log, discrete, and conditional spaces."""

import math
from typing import Any

import numpy as np

from app.ml_engine.optimization.grid_search import param_signature
from app.ml_engine.optimization.search_spaces import (
    ModelSearchSpace,
    SearchParamSpec,
    canonicalize_hyperparameters,
    is_param_active,
)

RANDOM_SEARCH_REPRODUCIBILITY_NOTE = (
    "Random Search uses NumPy's deterministic Generator (PCG64) seeded with `random_state`. "
    "Sequential trial execution with identical data, splits, and search space reproduces the "
    "same sampled hyperparameter sequence; parallel workers or library version changes may "
    "introduce minor floating-point ordering differences."
)


def _round_sig(value: float, sig: int = 6) -> float:
    if value == 0.0 or not math.isfinite(value):
        return 0.0
    digits = sig - int(math.floor(math.log10(abs(value)))) - 1
    return round(value, max(0, min(digits, 12)))


def sample_param_value(param: SearchParamSpec, rng: np.random.Generator) -> Any:
    """Sample one validated value from a declarative SearchParamSpec."""
    if param.param_type == "bool":
        opts = param.choices or (True, False)
        return bool(opts[int(rng.integers(0, len(opts)))])

    if param.distribution == "categorical" or param.param_type == "choice":
        opts = param.choices or param.grid_values or (param.default,)
        return opts[int(rng.integers(0, len(opts)))]

    if param.distribution == "discrete":
        opts = param.grid_values or param.choices or (param.default,)
        return opts[int(rng.integers(0, len(opts)))]

    if param.param_type in ("int", "int_or_none"):
        if param.nullable and float(rng.random()) < 0.2:
            return None
        lo = int(param.low if param.low is not None else param.default)
        hi = int(param.high if param.high is not None else lo)
        if lo >= hi:
            return lo
        if param.distribution == "log" and lo > 0:
            raw = 10.0 ** float(rng.uniform(math.log10(lo), math.log10(hi)))
            return int(max(lo, min(hi, round(raw))))
        if param.step and int(param.step) > 1:
            step = int(param.step)
            n_steps = (hi - lo) // step
            return int(lo + int(rng.integers(0, n_steps + 1)) * step)
        return int(rng.integers(lo, hi + 1))

    if param.param_type == "float":
        lo_f = float(param.low if param.low is not None else param.default)
        hi_f = float(param.high if param.high is not None else lo_f)
        if lo_f >= hi_f:
            return lo_f
        if param.distribution == "log" and lo_f > 0.0:
            raw = 10.0 ** float(rng.uniform(math.log10(lo_f), math.log10(hi_f)))
            return float(max(lo_f, min(hi_f, _round_sig(raw, 6))))
        if param.step and float(param.step) > 0.0:
            step_f = float(param.step)
            n_steps = int(math.floor((hi_f - lo_f + 1e-12) / step_f))
            if n_steps >= 1:
                val = lo_f + int(rng.integers(0, n_steps + 1)) * step_f
                return float(max(lo_f, min(hi_f, round(val, 6))))
        return float(round(float(rng.uniform(lo_f, hi_f)), 6))

    return param.default


def sample_one_configuration(
    space: ModelSearchSpace,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Sample one canonical, conditionally valid hyperparameter dictionary."""
    enabled = [p for p in space.params if p.enabled_by_default]
    unconditional = [p for p in enabled if not p.conditional_on]
    conditional = [p for p in enabled if p.conditional_on]

    chosen: dict[str, Any] = {}
    for p in [*unconditional, *conditional]:
        if is_param_active(p, chosen):
            chosen[p.name] = sample_param_value(p, rng)
    return canonicalize_hyperparameters(space.model_id, chosen, space)


def generate_random_search_trials(
    spaces: dict[str, ModelSearchSpace],
    *,
    max_trials: int,
    max_trials_per_model: int,
    random_state: int = 42,
    existing_signatures: set[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate reproducible, deduplicated Random Search trials across selected models."""
    rng = np.random.default_rng(int(random_state))
    seen: set[str] = set(existing_signatures or ())
    model_ids = list(spaces.keys())
    if not model_ids or max_trials <= 0:
        return []

    counts: dict[str, int] = {mid: 0 for mid in model_ids}
    exhausted: set[str] = set()
    trials: list[tuple[str, dict[str, Any]]] = []

    max_attempts_per_sample = 40
    while len(trials) < max_trials and len(exhausted) < len(model_ids):
        progressed = False
        for mid in model_ids:
            if len(trials) >= max_trials:
                break
            if mid in exhausted or counts[mid] >= max_trials_per_model:
                exhausted.add(mid)
                continue

            space = spaces[mid]
            found = False
            for _ in range(max_attempts_per_sample):
                candidate = sample_one_configuration(space, rng)
                sig = param_signature(mid, candidate)
                if sig not in seen:
                    seen.add(sig)
                    trials.append((mid, candidate))
                    counts[mid] += 1
                    found = True
                    progressed = True
                    break
            if not found:
                exhausted.add(mid)
        if not progressed:
            break

    return trials
