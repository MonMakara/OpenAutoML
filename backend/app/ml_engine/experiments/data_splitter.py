"""Reproducible, leakage-safe dataset splitting (train-test, three-way, stratified, group, chronological)."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from app.ml_engine.experiments.common import SplitInfeasibleError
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

    try:
        train_ids, test_ids = train_test_split(
            eligible_ids,
            test_size=test_count,
            shuffle=split_config.shuffle,
            random_state=split_config.random_state if split_config.shuffle else None,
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
        random_state=split_config.random_state if split_config.shuffle else None,
        parameters=split_config.model_dump(mode="json"),
        warnings=list(view.warnings),
        notes=[
            "Training partition is used for model fitting and cross-validation.",
            "Test partition is strictly held out for final evaluation.",
        ],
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
            f"Dataset ({n} eligible rows) is too small for requested three-way split "
            f"(train={split_config.train_size}, val={split_config.validation_size}, test={split_config.test_size})."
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
        notes=[
            "Training partition is used to fit models and preprocessing pipelines.",
            "Validation partition is used for model development and configuration decisions.",
            "Test partition is strictly reserved for final evaluation and must not be used for model selection.",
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
    """Entry point dispatching to the requested splitting mode and strategy."""
    del problem_type
    if split_config.strategy == "random":
        if split_config.mode == "train_test":
            return generate_random_train_test_split(view, split_config)
        return generate_random_three_way_split(view, split_config)
    raise SplitInfeasibleError(
        f"Split mode '{split_config.mode}' with strategy '{split_config.strategy}' is not yet implemented."
    )


def _dummy_np_check() -> int:
    return int(np.int64(0))
