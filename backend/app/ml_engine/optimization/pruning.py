"""Optional genuine fold-step intermediate trial pruning respecting direction and warmup rules."""

from collections import defaultdict
import math
from typing import Any

import numpy as np

from app.ml_engine.optimization.common import PruningStrategy
from app.ml_engine.optimization.config import PruningConfig


class FoldStepPruner:
    """Prunes underperforming CV trials using genuine per-fold running primary-metric means.

    Only compares trials at identical fold steps (e.g., mean after fold 2 vs. completed
    trials' means after fold 2), respects optimization direction (`maximize` vs. `minimize`),
    requires `min_completed_trials` warmup trials, and automatically disables when the
    validation strategy lacks comparable intermediate steps (e.g., single holdout or
    expanding-window time series splits).
    """

    def __init__(
        self,
        config: PruningConfig,
        *,
        direction: str,
        use_cv: bool,
        cv_strategy: str | None,
        total_folds: int,
    ) -> None:
        self._config = config
        self._maximize = direction == "maximize"
        self._history_by_step: dict[int, list[float]] = defaultdict(list)
        self._completed_trials = 0
        self.active = False
        self.disabled_reason: str | None = None

        if not config.enabled or config.strategy == PruningStrategy.NONE:
            self.disabled_reason = "Trial pruning is disabled by configuration."
        elif not use_cv:
            self.disabled_reason = (
                "Trial pruning disabled automatically because cross-validation is off "
                "(no comparable intermediate fold steps)."
            )
        elif cv_strategy == "time_series_split":
            self.disabled_reason = (
                "Trial pruning disabled automatically for time_series_split because early "
                "expanding windows have non-comparable sample sizes."
            )
        elif total_folds <= config.min_steps:
            self.disabled_reason = (
                f"Trial pruning disabled automatically because total_folds ({total_folds}) "
                f"does not exceed min_steps ({config.min_steps})."
            )
        else:
            self.active = True

    def record_completed_trial(
        self, fold_results: list[dict[str, Any]], *, primary_metric: str
    ) -> None:
        """Record genuine cumulative fold means from a fully completed trial."""
        if not self.active:
            return
        running: list[float] = []
        recorded_any = False
        for fr in fold_results:
            if fr.get("status") != "completed":
                continue
            val = (fr.get("metrics") or {}).get("values", {}).get(primary_metric)
            if val is None or not math.isfinite(float(val)):
                continue
            running.append(float(val))
            step = len(running)
            self._history_by_step[step].append(float(np.mean(running)))
            recorded_any = True
        if recorded_any:
            self._completed_trials += 1

    def should_prune(self, step: int, running_mean: float) -> tuple[bool, str | None]:
        """Return (True, reason) if intermediate score clearly trails historical completed trials."""
        if not self.active:
            return False, None
        if not math.isfinite(float(running_mean)):
            return False, None
        if step < self._config.min_steps:
            return False, None
        if self._completed_trials < self._config.min_completed_trials:
            return False, None

        history = self._history_by_step.get(step)
        if not history or len(history) < self._config.min_completed_trials:
            return False, None

        arr = np.asarray(history, dtype=np.float64)
        if self._config.strategy == PruningStrategy.MEDIAN:
            threshold = float(np.median(arr))
            label = "median"
        else:
            # For maximize: prune bottom `percentile` (e.g., 50 -> 50th percentile)
            # For minimize: prune top (worst) `100 - percentile`
            q = (
                float(self._config.percentile)
                if self._maximize
                else float(100.0 - self._config.percentile)
            )
            threshold = float(np.percentile(arr, q))
            label = f"p{self._config.percentile:.0f}"

        is_worse = (
            float(running_mean) < threshold if self._maximize else float(running_mean) > threshold
        )
        if is_worse:
            cmp_word = "below" if self._maximize else "above"
            return True, (
                f"Pruned at fold {step}: intermediate running mean {running_mean:.4f} was "
                f"{cmp_word} historical {label} threshold {threshold:.4f} across "
                f"{len(history)} completed trial(s)."
            )
        return False, None

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self._config.enabled,
            "active": self.active,
            "strategy": self._config.strategy.value,
            "min_completed_trials": self._config.min_completed_trials,
            "min_steps": self._config.min_steps,
            "disabled_reason": self.disabled_reason,
        }
