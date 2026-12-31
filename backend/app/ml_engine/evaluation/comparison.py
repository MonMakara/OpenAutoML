"""Unified compatible model comparison across training and optimization runs (Step 18 / AML-090)."""

from collections import defaultdict
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.ml_engine.evaluation.common import EvaluationSourceType
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY


class ComparableModelEntry(BaseModel):
    """Normalized candidate/trial entry for cross-run compatible comparison."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    source_kind: str  # "training" | "optimization" | "evaluation"
    run_id: str
    run_name: str
    model_id: str
    display_name: str
    label: str
    is_baseline: bool = False
    status: str = "completed"
    eligible_for_ranking: bool = True
    ineligibility_reason: str | None = None

    # Strict comparability attributes
    dataset_id: str
    dataset_checksum: str
    target_column: str
    problem_type: str
    evaluation_source: str
    split_id: str
    cv_strategy: str | None = None
    cv_n_splits: int | None = None
    averaging: str | None = None
    positive_label: str | None = None
    n_observations: int | None = None

    # Metrics & durations
    primary_metric: str
    metrics: dict[str, float | None] = Field(default_factory=dict)
    metric_stds: dict[str, float | None] = Field(default_factory=dict)
    fold_scores: list[float] = Field(default_factory=list)
    training_duration_seconds: float | None = None
    inference_duration_seconds: float | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


def _comparability_tuple(entry: ComparableModelEntry) -> tuple[Any, ...]:
    return (
        entry.dataset_id,
        entry.dataset_checksum,
        entry.target_column,
        entry.problem_type,
        entry.evaluation_source,
        entry.split_id,
        entry.cv_strategy or "",
        entry.cv_n_splits or 0,
        entry.averaging or "",
        entry.positive_label or "",
        entry.n_observations or 0,
    )


def _valid_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return round(fv, 6) if math.isfinite(fv) else None


def compare_model_entries(
    entries: list[ComparableModelEntry],
    *,
    rank_by_metric: str | None = None,
    sort_mode: str = "metric",  # "metric" | "variability" | "training_time" | "inference_time"
) -> dict[str, Any]:
    """Partition entries by strict comparability and rank eligible development candidates.

    Held-out test entries are strictly separated into `held_out_reporting_groups` rather than
    mixed into a development model-selection leaderboard.
    """
    dev_buckets: dict[tuple[Any, ...], list[ComparableModelEntry]] = defaultdict(list)
    held_out_entries: list[ComparableModelEntry] = []

    for e in entries:
        if e.evaluation_source == EvaluationSourceType.HELD_OUT_TEST.value:
            held_out_entries.append(e)
        else:
            dev_buckets[_comparability_tuple(e)].append(e)

    comparison_groups: list[dict[str, Any]] = []
    for g_idx, (_key_tuple, group_entries) in enumerate(dev_buckets.items(), start=1):
        rep = group_entries[0]
        metric_name = rank_by_metric or rep.primary_metric
        spec = METRICS_REGISTRY.get(metric_name)
        direction = spec.direction if spec is not None else "maximize"
        maximize = direction == "maximize"

        eligible: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        baselines: list[dict[str, Any]] = []

        for e in group_entries:
            score = _valid_float(e.metrics.get(metric_name))
            std_v = _valid_float(e.metric_stds.get(metric_name))
            row = e.model_dump(mode="json")
            row["ranking_metric"] = metric_name
            row["ranking_score"] = score
            row["ranking_std"] = std_v
            row["rank"] = None

            if e.is_baseline:
                row["exclusion_reason"] = "Baseline reference model (excluded from candidate rank)."
                baselines.append(row)
                continue

            if e.status != "completed" or not e.eligible_for_ranking or score is None:
                row["exclusion_reason"] = e.ineligibility_reason or (
                    f"Status is '{e.status}'."
                    if e.status != "completed"
                    else f"Metric '{metric_name}' is unavailable or non-finite."
                )
                excluded.append(row)
                continue

            eligible.append(row)

        def _sort_key(item: dict[str, Any], *, maximize_flag: bool = maximize) -> tuple[Any, ...]:
            sc = float(item["ranking_score"])
            dir_sc = -sc if maximize_flag else sc
            sd = float(item["ranking_std"]) if item["ranking_std"] is not None else float("inf")
            tr_t = (
                float(item["training_duration_seconds"])
                if item["training_duration_seconds"] is not None
                else float("inf")
            )
            inf_t = (
                float(item["inference_duration_seconds"])
                if item["inference_duration_seconds"] is not None
                else float("inf")
            )
            eid = str(item["entry_id"])
            if sort_mode == "variability":
                return (sd, dir_sc, tr_t, eid)
            if sort_mode == "training_time":
                return (tr_t, dir_sc, sd, eid)
            if sort_mode == "inference_time":
                return (inf_t, dir_sc, sd, eid)
            return (dir_sc, sd, tr_t, eid)

        ordered = sorted(eligible, key=_sort_key)
        for rank_num, item in enumerate(ordered, start=1):
            item["rank"] = rank_num

        comparison_groups.append(
            {
                "group_id": f"group_{g_idx}",
                "comparability_context": {
                    "dataset_id": rep.dataset_id,
                    "dataset_checksum": rep.dataset_checksum,
                    "target_column": rep.target_column,
                    "problem_type": rep.problem_type,
                    "evaluation_source": rep.evaluation_source,
                    "split_id": rep.split_id,
                    "cv_strategy": rep.cv_strategy,
                    "cv_n_splits": rep.cv_n_splits,
                    "averaging": rep.averaging,
                    "positive_label": rep.positive_label,
                    "n_observations": rep.n_observations,
                },
                "ranking_criterion": {
                    "metric": metric_name,
                    "direction": direction,
                    "sort_mode": sort_mode,
                    "tie_break_order": [
                        "primary_metric_directional",
                        "lower_cv_std",
                        "lower_training_duration",
                        "entry_id",
                    ],
                },
                "ranked_candidates": ordered,
                "baselines": baselines,
                "excluded_candidates": excluded,
                "total_entries": len(group_entries),
            }
        )

    warnings: list[str] = []
    if len(comparison_groups) > 1:
        warnings.append(
            f"Submitted candidates span {len(comparison_groups)} incompatible evaluation "
            "protocols (different dataset, split, task, evaluation source, or CV settings) and "
            "have been separated into distinct comparison groups rather than ranked together."
        )
    if held_out_entries:
        warnings.append(
            f"{len(held_out_entries)} held-out test evaluation record(s) are reported separately "
            "outside the development selection leaderboard."
        )

    return {
        "compatible_single_group": len(comparison_groups) <= 1 and len(held_out_entries) == 0,
        "group_count": len(comparison_groups),
        "comparison_groups": comparison_groups,
        "held_out_reports": [e.model_dump(mode="json") for e in held_out_entries],
        "warnings": warnings,
    }
