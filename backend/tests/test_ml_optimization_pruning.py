"""Step 10 tests: Optional genuine fold-step trial pruning (maximize, minimize, warmup, guards)."""

from app.ml_engine.optimization.common import PruningStrategy
from app.ml_engine.optimization.config import PruningConfig
from app.ml_engine.optimization.pruning import FoldStepPruner


def _fake_folds(scores: list[float], metric: str = "f1") -> list[dict]:
    return [
        {"fold_index": i, "status": "completed", "metrics": {"values": {metric: s}}}
        for i, s in enumerate(scores)
    ]


def test_median_pruner_respects_warmup_and_optimization_direction() -> None:
    cfg = PruningConfig(
        enabled=True, strategy=PruningStrategy.MEDIAN, min_completed_trials=3, min_steps=2
    )

    # Maximize (e.g. F1)
    p_max = FoldStepPruner(
        cfg, direction="maximize", use_cv=True, cv_strategy="stratified_kfold", total_folds=4
    )
    assert p_max.active is True
    p_max.record_completed_trial(_fake_folds([0.80, 0.82, 0.81, 0.83]), primary_metric="f1")
    p_max.record_completed_trial(_fake_folds([0.84, 0.86, 0.85, 0.87]), primary_metric="f1")
    # Only 2 trials completed (< min_completed_trials=3) -> must NOT prune
    assert p_max.should_prune(2, 0.10)[0] is False

    p_max.record_completed_trial(_fake_folds([0.82, 0.84, 0.83, 0.85]), primary_metric="f1")
    # Step 1 (< min_steps=2) -> must NOT prune
    assert p_max.should_prune(1, 0.10)[0] is False
    # Step 2: historical median at fold 2 is 0.83 -> 0.50 prunes, 0.90 continues
    pruned, reason = p_max.should_prune(2, 0.50)
    assert pruned is True and "below historical median" in (reason or "")
    assert p_max.should_prune(2, 0.90)[0] is False

    # Minimize (e.g. RMSE)
    p_min = FoldStepPruner(
        cfg, direction="minimize", use_cv=True, cv_strategy="kfold", total_folds=4
    )
    for rmse_vals in ([2.0, 2.2, 2.1, 2.3], [2.4, 2.6, 2.5, 2.7], [2.2, 2.4, 2.3, 2.5]):
        p_min.record_completed_trial(_fake_folds(rmse_vals, "rmse"), primary_metric="rmse")
    # Higher RMSE (8.0 > median ~2.3) gets pruned; lower RMSE (1.2) continues
    pruned_min, reason_min = p_min.should_prune(2, 8.0)
    assert pruned_min is True and "above historical median" in (reason_min or "")
    assert p_min.should_prune(2, 1.2)[0] is False


def test_pruner_auto_disables_for_time_series_and_non_cv() -> None:
    cfg = PruningConfig(
        enabled=True, strategy=PruningStrategy.MEDIAN, min_completed_trials=2, min_steps=2
    )
    p_ts = FoldStepPruner(
        cfg, direction="minimize", use_cv=True, cv_strategy="time_series_split", total_folds=5
    )
    assert p_ts.active is False
    assert "time_series_split" in (p_ts.disabled_reason or "")

    p_holdout = FoldStepPruner(
        cfg, direction="maximize", use_cv=False, cv_strategy=None, total_folds=0
    )
    assert p_holdout.active is False
