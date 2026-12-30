"""Partition integrity diagnostics for generated train/validation/test splits."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.eda.common import round_or_none
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.data_splitter import SplitResult


def _summarize_target_partition(
    series: pd.Series,
    problem_type: str,
    all_classes: list[str] | None = None,
) -> dict[str, Any]:
    n = int(len(series))
    missing = int(series.isna().sum())
    if problem_type == ProblemType.REGRESSION.value:
        num = pd.to_numeric(series, errors="coerce")
        fin = num[np.isfinite(num)]
        return {
            "valid_count": int(len(fin)),
            "missing_count": missing,
            "min": round_or_none(fin.min()) if len(fin) else None,
            "max": round_or_none(fin.max()) if len(fin) else None,
            "mean": round_or_none(fin.mean()) if len(fin) else None,
            "median": round_or_none(fin.median()) if len(fin) else None,
            "std": round_or_none(fin.std(ddof=1)) if len(fin) >= 2 else None,
        }

    valid = series.dropna().astype(str)
    counts = valid.value_counts()
    valid_n = int(len(valid))
    class_counts = {str(k): int(v) for k, v in counts.items()}
    class_pcts = {
        str(k): round((int(v) / valid_n) * 100.0, 2) if valid_n else 0.0 for k, v in counts.items()
    }
    missing_classes = [c for c in (all_classes or []) if c not in class_counts]
    minority_count = int(counts.min()) if len(counts) else 0
    return {
        "valid_count": valid_n,
        "missing_count": missing,
        "num_classes_present": len(class_counts),
        "class_counts": class_counts,
        "class_percentages": class_pcts,
        "missing_classes": missing_classes,
        "minority_class_count": minority_count,
        "row_count": n,
    }


def analyze_split_quality(
    df: pd.DataFrame,
    split_result: SplitResult,
    *,
    target_column: str,
    problem_type: str,
    selected_features: list[str],
    group_column: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    """Compute partition integrity diagnostics without leaking held-out data into modeling."""
    total_rows = int(len(df))
    eligible_total = (
        len(split_result.train_indices)
        + len(split_result.validation_indices)
        + len(split_result.test_indices)
    )

    partitions_map = {
        "train": split_result.train_indices,
        "validation": split_result.validation_indices,
        "test": split_result.test_indices,
    }

    all_classes: list[str] | None = None
    if problem_type != ProblemType.REGRESSION.value:
        elig_all = (
            split_result.train_indices + split_result.validation_indices + split_result.test_indices
        )
        all_classes = sorted(
            df.iloc[elig_all][target_column].dropna().astype(str).unique().tolist()
        )

    partition_summaries: dict[str, dict[str, Any]] = {}
    warnings: list[str] = list(split_result.warnings)

    for part_name, indices in partitions_map.items():
        if part_name == "validation" and split_result.mode == "train_test":
            continue
        sub_target = df.iloc[indices][target_column]
        target_stats = _summarize_target_partition(sub_target, problem_type, all_classes)
        pct = round((len(indices) / eligible_total) * 100.0, 2) if eligible_total else 0.0
        partition_summaries[part_name] = {
            "row_count": len(indices),
            "percentage_of_assigned": pct,
            "target_summary": target_stats,
        }
        if problem_type != ProblemType.REGRESSION.value and target_stats.get("missing_classes"):
            warnings.append(
                f"Partition '{part_name}' is missing class(es): "
                + ", ".join(target_stats["missing_classes"])
                + "."
            )

    group_diagnostics: dict[str, Any] | None = None
    if split_result.strategy == "group" and group_column and group_column in df.columns:
        part_groups: dict[str, set[str]] = {}
        group_counts: dict[str, int] = {}
        for part_name, indices in partitions_map.items():
            if part_name == "validation" and split_result.mode == "train_test":
                continue
            gset = set(df.iloc[indices][group_column].dropna().astype(str).tolist())
            part_groups[part_name] = gset
            group_counts[part_name] = len(gset)

        overlap_found = False
        names = list(part_groups.keys())
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if part_groups[a] & part_groups[b]:
                    overlap_found = True
        group_diagnostics = {
            "group_column": group_column,
            "groups_per_partition": group_counts,
            "zero_group_overlap_verified": not overlap_found,
        }

    chronological_diagnostics: dict[str, Any] | None = None
    if split_result.strategy == "chronological" and time_column and time_column in df.columns:
        parsed_all = pd.to_datetime(df[time_column], format="mixed", errors="coerce")
        bounds: dict[str, dict[str, str | None]] = {}
        ordered_ok = True
        prev_max: pd.Timestamp | None = None
        for part_name in ("train", "validation", "test"):
            if part_name == "validation" and split_result.mode == "train_test":
                continue
            idxs = partitions_map[part_name]
            ts = parsed_all.iloc[idxs].dropna()
            cur_min = pd.Timestamp(ts.min()) if len(ts) else None
            cur_max = pd.Timestamp(ts.max()) if len(ts) else None
            bounds[part_name] = {
                "start": cur_min.isoformat() if cur_min is not None else None,
                "end": cur_max.isoformat() if cur_max is not None else None,
            }
            if prev_max is not None and cur_min is not None and cur_min < prev_max:
                ordered_ok = False
            if cur_max is not None:
                prev_max = cur_max
        gap_count = sum(1 for r in split_result.excluded_rows if r.get("reason") == "temporal_gap")
        chronological_diagnostics = {
            "time_column": time_column,
            "date_ranges": bounds,
            "temporal_gap_rows_excluded": gap_count,
            "chronological_order_verified": ordered_ok,
        }

    return {
        "mode": split_result.mode,
        "strategy": split_result.strategy,
        "total_dataset_rows": total_rows,
        "assigned_rows": eligible_total,
        "excluded_rows_count": len(split_result.excluded_rows),
        "selected_feature_count": len(selected_features),
        "partitions": partition_summaries,
        "group_diagnostics": group_diagnostics,
        "chronological_diagnostics": chronological_diagnostics,
        "warnings": warnings,
        "governance_note": (
            "Partition diagnostics are provided strictly to verify split integrity (non-overlap, "
            "class coverage, group isolation, and temporal ordering). Held-out test statistics "
            "must never be used to fit preprocessing or tune modeling decisions."
        ),
    }
