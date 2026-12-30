"""Leakage-safe estimator early stopping strictly inside training folds (never outer val/test)."""

from dataclasses import asdict, dataclass
from typing import Any

from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.optimization.config import EarlyStoppingConfig

MIN_TRAIN_ROWS_FOR_EARLY_STOPPING = 40

# Only estimators with native scikit-learn inner training-split early stopping.
EARLY_STOPPING_SUPPORTED_MODELS: dict[str, dict[str, Any]] = {
    "hist_gradient_boosting_classifier": {
        "max_iter_param": "max_iter",
        "supports_bool_flag": True,
    },
    "hist_gradient_boosting_regressor": {
        "max_iter_param": "max_iter",
        "supports_bool_flag": True,
    },
    "gradient_boosting_classifier": {
        "max_iter_param": "n_estimators",
        "supports_bool_flag": False,
    },
    "gradient_boosting_regressor": {
        "max_iter_param": "n_estimators",
        "supports_bool_flag": False,
    },
}

ALLOWLISTED_EARLY_STOPPING_KEYS = frozenset(
    {"early_stopping", "validation_fraction", "n_iter_no_change", "tol"}
)


@dataclass(frozen=True)
class EarlyStoppingPlan:
    """Validated early-stopping plan for one estimator inside one training fold."""

    requested: bool
    active: bool
    protocol: str  # "disabled" | "inner_training_split"
    reason: str
    estimator_overrides: dict[str, Any]
    evaluation_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_early_stopping_plan(
    model_id: str,
    early_stopping_cfg: EarlyStoppingConfig,
    *,
    experiment_config: ExperimentConfig,
    train_fold_row_count: int,
) -> EarlyStoppingPlan:
    """Determine whether inner-split early stopping is safe and compatible for this fold."""
    if not early_stopping_cfg.enabled:
        return EarlyStoppingPlan(
            requested=False,
            active=False,
            protocol="disabled",
            reason="Early stopping is disabled in optimization configuration.",
            estimator_overrides={},
            evaluation_note="Estimator trains up to its configured maximum iterations.",
        )

    model_meta = EARLY_STOPPING_SUPPORTED_MODELS.get(model_id)
    if model_meta is None:
        return EarlyStoppingPlan(
            requested=True,
            active=False,
            protocol="disabled",
            reason=(
                f"Algorithm '{model_id}' does not support built-in inner-split early stopping; "
                "disabled automatically."
            ),
            estimator_overrides={},
            evaluation_note="Training proceeds without estimator early stopping.",
        )

    split_strat = experiment_config.split.strategy
    cv_strat = experiment_config.cross_validation.strategy
    if split_strat in ("group", "chronological") or cv_strat in (
        "group_kfold",
        "stratified_group_kfold",
        "time_series_split",
    ):
        return EarlyStoppingPlan(
            requested=True,
            active=False,
            protocol="disabled",
            reason=(
                f"Early stopping disabled automatically for split='{split_strat}' / "
                f"cv='{cv_strat}' because scikit-learn's internal random validation_fraction "
                "split would violate group or chronological boundaries."
            ),
            estimator_overrides={},
            evaluation_note="Preserves strict group/temporal boundaries without leakage.",
        )

    if int(train_fold_row_count) < MIN_TRAIN_ROWS_FOR_EARLY_STOPPING:
        return EarlyStoppingPlan(
            requested=True,
            active=False,
            protocol="disabled",
            reason=(
                f"Training fold has {train_fold_row_count} row(s), fewer than the minimum "
                f"{MIN_TRAIN_ROWS_FOR_EARLY_STOPPING} rows required for an inner validation split."
            ),
            estimator_overrides={},
            evaluation_note="Early stopping skipped on small training fold.",
        )

    overrides: dict[str, Any] = {
        "validation_fraction": float(early_stopping_cfg.validation_fraction),
        "n_iter_no_change": int(early_stopping_cfg.n_iter_no_change),
        "tol": float(early_stopping_cfg.tol),
    }
    if model_meta["supports_bool_flag"]:
        overrides["early_stopping"] = True

    return EarlyStoppingPlan(
        requested=True,
        active=True,
        protocol="inner_training_split",
        reason=(
            f"Enabled inner training-only early stopping (validation_fraction="
            f"{early_stopping_cfg.validation_fraction}, n_iter_no_change="
            f"{early_stopping_cfg.n_iter_no_change})."
        ),
        estimator_overrides=overrides,
        evaluation_note=(
            "Early stopping monitors an internal holdout carved strictly from the training fold; "
            "neither the outer CV validation fold nor the held-out test set participates."
        ),
    )


def extract_early_stopping_outcome(
    fitted_pipeline: Any,
    *,
    model_id: str,
    plan: EarlyStoppingPlan,
    configured_max_iterations: int | None = None,
) -> dict[str, Any]:
    """Extract actual stopping iteration from a fitted pipeline/estimator when available."""
    base_info = plan.to_dict()
    if not plan.active or fitted_pipeline is None:
        return {**base_info, "stopped_early": False, "stopping_iteration": None}

    est = getattr(fitted_pipeline, "estimator", getattr(fitted_pipeline, "estimator_", None))
    # Unwrap TransformedTargetRegressor if present on regression pipelines
    inner = getattr(est, "regressor_", est)
    n_iter = getattr(inner, "n_iter_", None)
    if n_iter is None:
        estimators_arr = getattr(inner, "estimators_", None)
        if estimators_arr is not None:
            try:
                n_iter = int(len(estimators_arr))
            except TypeError:
                n_iter = None
    else:
        n_iter = int(n_iter)

    max_it = configured_max_iterations
    if max_it is None:
        meta = EARLY_STOPPING_SUPPORTED_MODELS.get(model_id, {})
        max_it_name = meta.get("max_iter_param")
        if max_it_name and inner is not None:
            val = getattr(inner, max_it_name, None)
            if val is not None:
                max_it = int(val)

    stopped_early = bool(n_iter is not None and max_it is not None and n_iter < max_it)
    return {
        **base_info,
        "configured_max_iterations": max_it,
        "stopping_iteration": n_iter,
        "stopped_early": stopped_early,
    }
