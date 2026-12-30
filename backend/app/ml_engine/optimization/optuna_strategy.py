"""Optional Bayesian (TPE) hyperparameter optimization via Optuna with single authoritative state."""

from collections.abc import Callable
import importlib
import importlib.util
import time
from typing import Any

from app.ml_engine.optimization.common import OptimizationMethod
from app.ml_engine.optimization.exceptions import OptunaUnavailableError
from app.ml_engine.optimization.search_spaces import (
    ModelSearchSpace,
    SearchParamSpec,
    canonicalize_hyperparameters,
    is_param_active,
)

OPTUNA_STATE_POLICY_NOTE = (
    "OpenAutoML's SQLite database is the sole authoritative store for optimization runs and "
    "trial records. Optuna runs strictly in-memory inside the isolated worker process using "
    "TPESampler to avoid SQLite lock contention and duplicate state divergence. Resuming an "
    "interrupted Optuna run continues remaining trials as a fresh in-memory continuation "
    "seeded from completed trial records when possible and does not guarantee bit-for-bit "
    "identical search trajectory."
)

OPTUNA_REPRODUCIBILITY_NOTE = (
    "Single-worker sequential TPESampler runs with a fixed seed are deterministic for identical "
    "environment versions; parallel adaptive trials or resumed continuations may reduce exact "
    "reproducibility."
)


def is_optuna_available() -> bool:
    """Return True if optional third-party package `optuna` is installed."""
    return importlib.util.find_spec("optuna") is not None


def get_optuna_status() -> dict[str, Any]:
    """Return structured availability and governance metadata for Optuna."""
    avail = is_optuna_available()
    version: str | None = None
    if avail:
        try:
            mod = importlib.import_module("optuna")
            version = getattr(mod, "__version__", None)
        except Exception:  # noqa: BLE001
            avail = False
    return {
        "available": avail,
        "package": "optuna",
        "version": version,
        "dependency_note": (
            None
            if avail
            else (
                "Optional dependency 'optuna' is not installed in this environment. "
                "Install 'optuna' to enable Bayesian (TPE) search; Grid Search and Random "
                "Search remain fully available."
            )
        ),
        "state_policy": OPTUNA_STATE_POLICY_NOTE,
        "reproducibility_note": OPTUNA_REPRODUCIBILITY_NOTE,
    }


def list_optimization_methods() -> list[dict[str, Any]]:
    """Authoritative catalog of supported optimization strategies and runtime availability."""
    opt_status = get_optuna_status()
    return [
        {
            "id": OptimizationMethod.GRID_SEARCH.value,
            "label": "Grid Search",
            "available": True,
            "dependency_note": None,
            "supports_pruning": True,
            "description": (
                "Exhaustively evaluates every valid combination in a bounded finite search grid "
                "in deterministic order, skipping inactive conditional parameters."
            ),
        },
        {
            "id": OptimizationMethod.RANDOM_SEARCH.value,
            "label": "Random Search (Recommended)",
            "available": True,
            "dependency_note": None,
            "supports_pruning": True,
            "description": (
                "Reproducibly samples hyperparameter configurations across continuous, logarithmic, "
                "discrete, and conditional spaces within a fixed trial budget."
            ),
        },
        {
            "id": OptimizationMethod.OPTUNA_TPE.value,
            "label": "Bayesian Optimization (Optuna TPE — Optional)",
            "available": opt_status["available"],
            "dependency_note": opt_status["dependency_note"],
            "supports_pruning": True,
            "description": (
                "Adaptive Tree-structured Parzen Estimator (TPE) search using Optuna when "
                "installed. Uses validation-only CV scores and supports genuine fold pruning."
            ),
            "state_policy": opt_status["state_policy"],
            "reproducibility_note": opt_status["reproducibility_note"],
        },
    ]


def _suggest_param(trial: Any, prefix: str, param: SearchParamSpec) -> Any:
    key = f"{prefix}__{param.name}"
    if param.param_type == "bool":
        opts = list(param.choices or (True, False))
        return bool(trial.suggest_categorical(key, opts))

    if param.distribution == "categorical" or param.param_type == "choice":
        opts = list(param.choices or param.grid_values or (param.default,))
        return trial.suggest_categorical(key, opts)

    if param.distribution == "discrete":
        opts = list(param.grid_values or param.choices or (param.default,))
        return trial.suggest_categorical(key, opts)

    if param.param_type in ("int", "int_or_none"):
        if param.nullable:
            is_none = bool(trial.suggest_categorical(f"{key}__is_none", [False, True]))
            if is_none:
                return None
        lo = int(param.low if param.low is not None else param.default)
        hi = int(param.high if param.high is not None else lo)
        if lo >= hi:
            return lo
        if param.distribution == "log" and lo > 0:
            return int(trial.suggest_int(key, lo, hi, log=True))
        step = int(param.step) if param.step and int(param.step) >= 1 else 1
        return int(trial.suggest_int(key, lo, hi, step=step))

    if param.param_type == "float":
        lo_f = float(param.low if param.low is not None else param.default)
        hi_f = float(param.high if param.high is not None else lo_f)
        if lo_f >= hi_f:
            return lo_f
        if param.distribution == "log" and lo_f > 0.0:
            return float(trial.suggest_float(key, lo_f, hi_f, log=True))
        if param.step and float(param.step) > 0.0:
            return float(trial.suggest_float(key, lo_f, hi_f, step=float(param.step)))
        return float(trial.suggest_float(key, lo_f, hi_f))

    return param.default


def suggest_params_for_space(trial: Any, space: ModelSearchSpace) -> dict[str, Any]:
    """Use an Optuna trial to suggest a valid conditional hyperparameter dict for one model."""
    enabled = [p for p in space.params if p.enabled_by_default]
    unconditional = [p for p in enabled if not p.conditional_on]
    conditional = [p for p in enabled if p.conditional_on]

    chosen: dict[str, Any] = {}
    for p in [*unconditional, *conditional]:
        if is_param_active(p, chosen):
            chosen[p.name] = _suggest_param(trial, space.model_id, p)
    return canonicalize_hyperparameters(space.model_id, chosen, space)


def run_optuna_tpe_loop(
    spaces: dict[str, ModelSearchSpace],
    *,
    direction: str,
    max_trials: int,
    max_trials_per_model: int,
    random_state: int,
    evaluate_fn: Callable[
        [str, dict[str, Any], Callable[[int, float], bool] | None], dict[str, Any]
    ],
    max_duration_seconds: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    pruning_enabled: bool = False,
    optuna_module: Any = None,
) -> list[dict[str, Any]]:
    """Run an in-memory Optuna TPE study per selected model respecting budgets and cancellation."""
    optuna_mod = optuna_module
    if optuna_mod is None:
        if not is_optuna_available():
            raise OptunaUnavailableError(
                "Optuna optimization requested, but optional dependency 'optuna' is not installed. "
                "Use 'random_search' or 'grid_search', or install optuna."
            )
        optuna_mod = importlib.import_module("optuna")

    if hasattr(optuna_mod, "logging") and hasattr(optuna_mod.logging, "set_verbosity"):
        optuna_mod.logging.set_verbosity(getattr(optuna_mod.logging, "WARNING", 30))

    opt_dir = "maximize" if direction == "maximize" else "minimize"
    model_ids = list(spaces.keys())
    if not model_ids or max_trials <= 0:
        return []

    t0 = time.perf_counter()
    trial_outcomes: list[dict[str, Any]] = []
    remaining_total = int(max_trials)
    per_model_base = max(1, remaining_total // len(model_ids))

    for m_idx, mid in enumerate(model_ids):
        if remaining_total <= 0:
            break
        if cancel_check is not None and cancel_check():
            break
        if max_duration_seconds is not None and (time.perf_counter() - t0) >= max_duration_seconds:
            break

        space = spaces[mid]
        models_left = len(model_ids) - m_idx
        model_quota = min(
            int(max_trials_per_model),
            remaining_total if models_left == 1 else max(per_model_base, 1),
        )

        sampler = optuna_mod.samplers.TPESampler(seed=int(random_state) + m_idx)
        pruner = (
            optuna_mod.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
            if pruning_enabled and hasattr(optuna_mod, "pruners")
            else (optuna_mod.pruners.NopPruner() if hasattr(optuna_mod, "pruners") else None)
        )
        study_kwargs: dict[str, Any] = {"direction": opt_dir, "sampler": sampler}
        if pruner is not None:
            study_kwargs["pruner"] = pruner
        study = optuna_mod.create_study(**study_kwargs)

        def _objective(
            trial: Any,
            _mid: str = mid,
            _space: ModelSearchSpace = space,
            _study: Any = study,
        ) -> float:
            if cancel_check is not None and cancel_check():
                _study.stop()
                raise optuna_mod.exceptions.TrialPruned("Cancelled")
            if (
                max_duration_seconds is not None
                and (time.perf_counter() - t0) >= max_duration_seconds
            ):
                _study.stop()
                raise optuna_mod.exceptions.TrialPruned("Duration budget reached")

            params = suggest_params_for_space(trial, _space)

            def _step_prune_cb(step_idx: int, score: float) -> bool:
                if not pruning_enabled:
                    return False
                if hasattr(trial, "report") and hasattr(trial, "should_prune"):
                    trial.report(float(score), step=step_idx)
                    return bool(trial.should_prune())
                return False

            outcome = evaluate_fn(_mid, params, _step_prune_cb if pruning_enabled else None)
            trial_outcomes.append(outcome)

            if outcome.get("status") == "pruned":
                raise optuna_mod.exceptions.TrialPruned(
                    outcome.get("pruning_reason") or "Pruned by intermediate score."
                )
            val = outcome.get("primary_metric_value")
            if outcome.get("status") != "completed" or val is None:
                raise optuna_mod.exceptions.TrialPruned(
                    outcome.get("error_message") or "Trial did not produce a valid score."
                )
            return float(val)

        study.optimize(_objective, n_trials=model_quota, catch=(Exception,))
        remaining_total = max(0, int(max_trials) - len(trial_outcomes))

    return trial_outcomes
