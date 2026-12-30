"""Reproducible, leakage-safe dataset splitting (random, stratified, group, chronological)."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from app.ml_engine.experiments.common import ProblemType, SplitInfeasibleError
from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.preparation_boundaries import EligibleDatasetView

SPLITTING_STRATEGIES_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "random",
        "label": "Random Splitting",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "description": "Randomly partitions independent observations using a reproducible random seed.",
        "requires_column": None,
        "supports_shuffle": True,
    },
    {
        "id": "stratified",
        "label": "Stratified Splitting",
        "supported_problem_types": ["binary_classification", "multiclass_classification"],
        "description": "Preserves target class proportions across partitions where mathematically feasible.",
        "requires_column": None,
        "supports_shuffle": True,
    },
    {
        "id": "group",
        "label": "Group-Based Splitting",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "description": "Ensures all observations sharing a group identifier stay strictly inside one partition.",
        "requires_column": "group_column",
        "supports_shuffle": True,
    },
    {
        "id": "chronological",
        "label": "Chronological Splitting",
        "supported_problem_types": [
            "binary_classification",
            "multiclass_classification",
            "regression",
        ],
        "description": (
            "Orders observations by timestamp so earlier records form training and later records "
            "form validation/test (no shuffling; optional temporal gap)."
        ),
        "requires_column": "time_column",
        "supports_shuffle": False,
    },
)


@dataclass(frozen=True)
class SplitResult:
    """Reproducible partition membership referencing stable 0-based original dataset row positions."""

    mode: str
    strategy: str
    train_indices: list[int]
    validation_indices: list[int]
    test_indices: list[int]
    excluded_rows: list[dict[str, Any]]
    random_state: int | None
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def verify_integrity(self, eligible_ids: list[int]) -> None:
        """Assert zero overlap across partitions and complete accounting of eligible rows."""
        tr_set = set(self.train_indices)
        va_set = set(self.validation_indices)
        te_set = set(self.test_indices)
        if (tr_set & va_set) or (tr_set & te_set) or (va_set & te_set):
            raise SplitInfeasibleError(
                "Internal split integrity violation: partition overlap detected."
            )
        if not self.train_indices:
            raise SplitInfeasibleError("Generated training partition is empty.")
        if not self.test_indices:
            raise SplitInfeasibleError("Generated test partition is empty.")
        if self.mode == "train_validation_test" and not self.validation_indices:
            raise SplitInfeasibleError("Generated validation partition is empty.")

        gap_excluded = {
            int(r["row_position"]) for r in self.excluded_rows if r.get("reason") == "temporal_gap"
        }
        accounted = tr_set | va_set | te_set | gap_excluded
        if accounted != set(eligible_ids):
            raise SplitInfeasibleError("Split manifest does not account for all eligible rows.")

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "strategy": self.strategy,
            "random_state": self.random_state,
            "parameters": self.parameters,
            "partition_sizes": {
                "train": len(self.train_indices),
                "validation": len(self.validation_indices),
                "test": len(self.test_indices),
                "excluded": len(self.excluded_rows),
            },
            "train_indices": self.train_indices,
            "validation_indices": self.validation_indices,
            "test_indices": self.test_indices,
            "excluded_rows": self.excluded_rows,
            "warnings": self.warnings,
            "notes": self.notes,
        }


def _standard_role_notes(mode: str) -> list[str]:
    if mode == "train_validation_test":
        return [
            "Training partition is used to fit models and preprocessing pipelines.",
            "Validation partition is used for model development and configuration decisions.",
            "Test partition is strictly reserved for final evaluation and must not be used for model selection.",
        ]
    return [
        "Training partition is used for model fitting and cross-validation.",
        "Test partition is strictly held out for final evaluation.",
    ]


def generate_random_train_test_split(
    view: EligibleDatasetView,
    split_config: SplitConfig,
) -> SplitResult:
    """Generate a reproducible two-way random train-test split."""
    eligible_ids = list(view.eligible_row_ids)
    n = len(eligible_ids)
    if n < 2:
        raise SplitInfeasibleError(
            "At least 2 eligible observations are required for train-test splitting."
        )

    test_count = max(1, int(round(n * split_config.test_size)))
    if test_count >= n:
        test_count = n - 1

    seed = split_config.random_state if split_config.shuffle else None
    try:
        train_ids, test_ids = train_test_split(
            eligible_ids,
            test_size=test_count,
            shuffle=split_config.shuffle,
            random_state=seed,
        )
    except ValueError as exc:
        raise SplitInfeasibleError(f"Train-test split failed: {exc}") from exc

    result = SplitResult(
        mode="train_test",
        strategy="random",
        train_indices=[int(i) for i in train_ids],
        validation_indices=[],
        test_indices=[int(i) for i in test_ids],
        excluded_rows=list(view.excluded_rows),
        random_state=seed,
        parameters=split_config.model_dump(mode="json"),
        warnings=list(view.warnings),
        notes=_standard_role_notes("train_test"),
    )
    result.verify_integrity(eligible_ids)
    return result


def generate_random_three_way_split(
    view: EligibleDatasetView,
    split_config: SplitConfig,
) -> SplitResult:
    """Generate a reproducible three-way random train/validation/test split."""
    eligible_ids = list(view.eligible_row_ids)
    n = len(eligible_ids)
    if n < 3:
        raise SplitInfeasibleError(
            "At least 3 eligible observations are required for train-validation-test splitting."
        )

    test_count = max(1, int(round(n * split_config.test_size)))
    val_count = max(1, int(round(n * split_config.validation_size)))
    if test_count + val_count >= n:
        raise SplitInfeasibleError(
            f"Dataset ({n} eligible rows) is too small for requested three-way split."
        )

    seed = split_config.random_state if split_config.shuffle else None
    try:
        train_val_ids, test_ids = train_test_split(
            eligible_ids,
            test_size=test_count,
            shuffle=split_config.shuffle,
            random_state=seed,
        )
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=val_count,
            shuffle=split_config.shuffle,
            random_state=(seed + 1) if seed is not None else None,
        )
    except ValueError as exc:
        raise SplitInfeasibleError(f"Three-way split failed: {exc}") from exc

    result = SplitResult(
        mode="train_validation_test",
        strategy="random",
        train_indices=[int(i) for i in train_ids],
        validation_indices=[int(i) for i in val_ids],
        test_indices=[int(i) for i in test_ids],
        excluded_rows=list(view.excluded_rows),
        random_state=seed,
        parameters=split_config.model_dump(mode="json"),
        warnings=list(view.warnings),
        notes=_standard_role_notes("train_validation_test"),
    )
    result.verify_integrity(eligible_ids)
    return result


def generate_stratified_split(
    view: EligibleDatasetView,
    split_config: SplitConfig,
    *,
    problem_type: str,
) -> SplitResult:
    """Generate a reproducible stratified two-way or three-way classification split.

    Never silently falls back to random splitting when class constraints cannot be met.
    """
    if problem_type == ProblemType.REGRESSION.value:
        raise SplitInfeasibleError(
            "Stratified splitting applies to classification targets only; use random, group, "
            "or chronological splitting for regression."
        )

    eligible_ids = list(view.eligible_row_ids)
    y_labels = view.y_eligible.astype(str).to_numpy()
    n = len(eligible_ids)
    unique_classes, class_counts = np.unique(y_labels, return_counts=True)
    n_classes = int(len(unique_classes))
    min_class_count = int(class_counts.min()) if class_counts.size else 0

    required_per_class = 3 if split_config.mode == "train_validation_test" else 2
    if min_class_count < required_per_class:
        raise SplitInfeasibleError(
            f"Stratified {split_config.mode} split requires at least {required_per_class} "
            f"observations per class, but the rarest class has only {min_class_count}."
        )

    test_count = max(n_classes, int(round(n * split_config.test_size)))
    seed = split_config.random_state

    if split_config.mode == "train_test":
        if n - test_count < n_classes:
            raise SplitInfeasibleError(
                f"Dataset ({n} rows, {n_classes} classes) cannot satisfy stratified train-test split."
            )
        try:
            train_ids, test_ids = train_test_split(
                eligible_ids,
                test_size=test_count,
                stratify=y_labels,
                shuffle=True,
                random_state=seed,
            )
        except ValueError as exc:
            raise SplitInfeasibleError(
                f"Stratified train-test split is mathematically infeasible: {exc}"
            ) from exc
        val_ids: list[int] = []
    else:
        val_count = max(n_classes, int(round(n * split_config.validation_size)))
        if n - test_count - val_count < n_classes:
            raise SplitInfeasibleError(
                f"Dataset ({n} rows, {n_classes} classes) cannot satisfy stratified three-way split."
            )
        try:
            tv_pos, test_pos = train_test_split(
                np.arange(n),
                test_size=test_count,
                stratify=y_labels,
                shuffle=True,
                random_state=seed,
            )
            tr_pos, va_pos = train_test_split(
                tv_pos,
                test_size=val_count,
                stratify=y_labels[tv_pos],
                shuffle=True,
                random_state=seed + 1,
            )
        except ValueError as exc:
            raise SplitInfeasibleError(
                f"Stratified three-way split is mathematically infeasible: {exc}"
            ) from exc
        train_ids = [eligible_ids[int(p)] for p in tr_pos]
        val_ids = [eligible_ids[int(p)] for p in va_pos]
        test_ids = [eligible_ids[int(p)] for p in test_pos]

    result = SplitResult(
        mode=split_config.mode,
        strategy="stratified",
        train_indices=[int(i) for i in train_ids],
        validation_indices=[int(i) for i in val_ids],
        test_indices=[int(i) for i in test_ids],
        excluded_rows=list(view.excluded_rows),
        random_state=seed,
        parameters=split_config.model_dump(mode="json"),
        warnings=list(view.warnings),
        notes=_standard_role_notes(split_config.mode)
        + ["Class proportions are preserved across partitions via stratification."],
    )
    result.verify_integrity(eligible_ids)
    return result


def generate_group_split(
    view: EligibleDatasetView,
    split_config: SplitConfig,
) -> SplitResult:
    """Generate a reproducible group-isolated split with zero group overlap across partitions."""
    if view.groups_eligible is None:
        raise SplitInfeasibleError("Group splitting requires a valid group_column.")

    eligible_ids = list(view.eligible_row_ids)
    groups = view.groups_eligible.astype(str).to_numpy()
    unique_groups = np.unique(groups)
    n_groups = int(len(unique_groups))

    min_groups = 3 if split_config.mode == "train_validation_test" else 2
    if n_groups < min_groups:
        raise SplitInfeasibleError(
            f"Group {split_config.mode} split requires at least {min_groups} unique groups, "
            f"but only {n_groups} unique group(s) were found."
        )

    seed = split_config.random_state
    dummy_x = np.zeros((len(eligible_ids), 1))

    try:
        gss_test = GroupShuffleSplit(
            n_splits=1, test_size=split_config.test_size, random_state=seed
        )
        tv_pos, test_pos = next(gss_test.split(dummy_x, groups=groups))
    except ValueError as exc:
        raise SplitInfeasibleError(f"Group split infeasible: {exc}") from exc

    if split_config.mode == "train_test":
        train_ids = [eligible_ids[int(p)] for p in tv_pos]
        val_ids: list[int] = []
        test_ids = [eligible_ids[int(p)] for p in test_pos]
    else:
        tv_groups = groups[tv_pos]
        if len(np.unique(tv_groups)) < 2:
            raise SplitInfeasibleError(
                "Not enough remaining unique groups in train+validation pool for a three-way group split."
            )
        rel_val = split_config.validation_size / (
            split_config.train_size + split_config.validation_size
        )
        try:
            gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
            tr_sub, va_sub = next(gss_val.split(np.zeros((len(tv_pos), 1)), groups=tv_groups))
        except ValueError as exc:
            raise SplitInfeasibleError(f"Three-way group split infeasible: {exc}") from exc
        train_ids = [eligible_ids[int(tv_pos[int(p)])] for p in tr_sub]
        val_ids = [eligible_ids[int(tv_pos[int(p)])] for p in va_sub]
        test_ids = [eligible_ids[int(p)] for p in test_pos]

    result = SplitResult(
        mode=split_config.mode,
        strategy="group",
        train_indices=train_ids,
        validation_indices=val_ids,
        test_indices=test_ids,
        excluded_rows=list(view.excluded_rows),
        random_state=seed,
        parameters=split_config.model_dump(mode="json"),
        warnings=list(view.warnings),
        notes=_standard_role_notes(split_config.mode)
        + ["All observations sharing a group ID are strictly isolated within a single partition."],
    )
    result.verify_integrity(eligible_ids)
    return result


def generate_chronological_split(
    view: EligibleDatasetView,
    split_config: SplitConfig,
) -> SplitResult:
    """Generate a deterministic temporal split (earlier -> train, later -> val/test) with optional gap."""
    if view.time_eligible is None:
        raise SplitInfeasibleError("Chronological splitting requires a valid time_column.")

    eligible_ids = list(view.eligible_row_ids)
    n = len(eligible_ids)
    gap = int(split_config.temporal_gap)

    # Stable sort by timestamp ascending, breaking ties by original row position.
    order = np.argsort(view.time_eligible.to_numpy(), kind="mergesort")
    sorted_ids = [eligible_ids[int(pos)] for pos in order]

    excluded = list(view.excluded_rows)

    if split_config.mode == "train_test":
        usable = n - gap
        if usable < 2:
            raise SplitInfeasibleError(
                f"Temporal gap ({gap}) leaves fewer than 2 rows for train-test splitting."
            )
        test_count = max(1, int(round(usable * split_config.test_size)))
        train_count = usable - test_count
        if train_count < 1 or test_count < 1:
            raise SplitInfeasibleError(
                "Chronological train-test split produced an empty partition."
            )

        train_ids = sorted_ids[:train_count]
        gap_ids = sorted_ids[train_count : train_count + gap]
        test_ids = sorted_ids[train_count + gap :]
        val_ids: list[int] = []
        for gid in gap_ids:
            excluded.append({"row_position": int(gid), "reason": "temporal_gap"})
    else:
        usable = n - 2 * gap
        if usable < 3:
            raise SplitInfeasibleError(
                f"Temporal gap ({gap} x 2 boundaries) leaves fewer than 3 rows for three-way splitting."
            )
        test_count = max(1, int(round(usable * split_config.test_size)))
        val_count = max(1, int(round(usable * split_config.validation_size)))
        train_count = usable - val_count - test_count
        if train_count < 1 or val_count < 1 or test_count < 1:
            raise SplitInfeasibleError(
                "Chronological three-way split produced an empty partition; reduce gap or adjust sizes."
            )
        idx1 = train_count
        idx2 = idx1 + gap
        idx3 = idx2 + val_count
        idx4 = idx3 + gap

        train_ids = sorted_ids[:idx1]
        gap1_ids = sorted_ids[idx1:idx2]
        val_ids = sorted_ids[idx2:idx3]
        gap2_ids = sorted_ids[idx3:idx4]
        test_ids = sorted_ids[idx4:]
        for gid in gap1_ids + gap2_ids:
            excluded.append({"row_position": int(gid), "reason": "temporal_gap"})

    result = SplitResult(
        mode=split_config.mode,
        strategy="chronological",
        train_indices=train_ids,
        validation_indices=val_ids,
        test_indices=test_ids,
        excluded_rows=excluded,
        random_state=None,
        parameters=split_config.model_dump(mode="json"),
        warnings=list(view.warnings),
        notes=_standard_role_notes(split_config.mode)
        + [
            "Ordered chronologically with no shuffling (earlier observations train, later evaluate). "
            "This prepares supervised tabular datasets with temporal order; it is not an autoregressive forecasting engine."
        ],
    )
    result.verify_integrity(eligible_ids)
    return result


def generate_dataset_split(
    view: EligibleDatasetView,
    split_config: SplitConfig,
    *,
    problem_type: str,
) -> SplitResult:
    """Entry point dispatching to random, stratified, group, or chronological splitting."""
    if split_config.strategy == "random":
        if split_config.mode == "train_test":
            return generate_random_train_test_split(view, split_config)
        return generate_random_three_way_split(view, split_config)
    if split_config.strategy == "stratified":
        return generate_stratified_split(view, split_config, problem_type=problem_type)
    if split_config.strategy == "group":
        return generate_group_split(view, split_config)
    if split_config.strategy == "chronological":
        return generate_chronological_split(view, split_config)
    raise SplitInfeasibleError(f"Unsupported splitting strategy '{split_config.strategy}'.")
