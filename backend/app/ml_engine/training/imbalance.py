"""Training-only class imbalance resampling (never applied to validation or test splits)."""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from app.ml_engine.experiments.config import ClassImbalanceConfig
from app.ml_engine.training.common import MAX_RESAMPLED_ROWS, MAX_SYNTHETIC_SAMPLE_MULTIPLIER
from app.ml_engine.training.exceptions import TrainingCompatibilityError


def _class_counts(y: np.ndarray) -> dict[str, int]:
    uniq, cnts = np.unique(y, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(uniq, cnts, strict=True)}


def _slice_rows(X: Any, indices: np.ndarray) -> Any:
    if sparse.issparse(X):
        return X.tocsr()[indices]
    return np.asarray(X)[indices]


def _stack_rows(parts: list[Any]) -> Any:
    if any(sparse.issparse(p) for p in parts):
        return sparse.vstack(
            [p.tocsr() if sparse.issparse(p) else sparse.csr_matrix(p) for p in parts]
        )
    return np.vstack(parts)


def apply_training_resampling(
    X_train: Any,
    y_train: np.ndarray,
    config: ClassImbalanceConfig,
    *,
    random_state: int = 42,
    has_categorical_features: bool = False,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Apply configured training-only resampling strictly to a training partition/fold.

    Never silently changes the requested strategy; raises `TrainingCompatibilityError` when
    the selected strategy is incompatible with the data representation or class counts.
    """
    y_arr = np.asarray(y_train, dtype=int)
    n_before = int(len(y_arr))
    counts_before = _class_counts(y_arr)
    strategy = config.strategy

    if strategy in ("none", "class_weight"):
        return (
            X_train,
            y_arr,
            {
                "strategy": strategy,
                "applied_resampling": False,
                "rows_before": n_before,
                "rows_after": n_before,
                "class_counts_before": counts_before,
                "class_counts_after": counts_before,
                "training_only_verified": True,
            },
        )

    uniq, cnts = np.unique(y_arr, return_counts=True)
    if len(uniq) < 2:
        raise TrainingCompatibilityError(
            "Training partition contains fewer than 2 classes; cannot apply resampling."
        )

    rng = np.random.default_rng(random_state)
    max_count = int(cnts.max())
    min_count = int(cnts.min())

    if strategy == "random_oversampling":
        target_total = max_count * len(uniq)
        if (
            target_total > MAX_RESAMPLED_ROWS
            or target_total > n_before * MAX_SYNTHETIC_SAMPLE_MULTIPLIER
        ):
            raise TrainingCompatibilityError(
                f"Random oversampling would expand training data from {n_before:,} to "
                f"{target_total:,} rows, exceeding safety limits. Consider 'class_weight' instead."
            )
        selected_indices: list[np.ndarray] = []
        for cls_id, cls_cnt in zip(uniq, cnts, strict=True):
            cls_idx = np.flatnonzero(y_arr == cls_id)
            if cls_cnt < max_count:
                extra = rng.choice(cls_idx, size=max_count - int(cls_cnt), replace=True)
                cls_idx = np.concatenate([cls_idx, extra])
            selected_indices.append(cls_idx)
        merged_idx = np.concatenate(selected_indices)
        rng.shuffle(merged_idx)
        X_out = _slice_rows(X_train, merged_idx)
        y_out = y_arr[merged_idx]

    elif strategy == "random_undersampling":
        if min_count < 2:
            raise TrainingCompatibilityError(
                "Random undersampling requires at least 2 training samples in the minority class."
            )
        selected_indices = []
        for cls_id, cls_cnt in zip(uniq, cnts, strict=True):
            cls_idx = np.flatnonzero(y_arr == cls_id)
            if cls_cnt > min_count:
                cls_idx = rng.choice(cls_idx, size=min_count, replace=False)
            selected_indices.append(cls_idx)
        merged_idx = np.concatenate(selected_indices)
        rng.shuffle(merged_idx)
        X_out = _slice_rows(X_train, merged_idx)
        y_out = y_arr[merged_idx]

    elif strategy == "smote":
        if has_categorical_features:
            raise TrainingCompatibilityError(
                "SMOTE interpolates continuously in numeric space and cannot be blindly applied "
                "to categorical or one-hot encoded features. Use 'class_weight', "
                "'random_oversampling', or 'random_undersampling' instead."
            )
        if sparse.issparse(X_train):
            raise TrainingCompatibilityError(
                "SMOTE requires dense continuous numeric features rather than sparse matrices. "
                "Use 'class_weight' or 'random_oversampling' instead."
            )
        X_dense = np.asarray(X_train, dtype=float)
        if np.any(np.isnan(X_dense)) or np.any(np.isinf(X_dense)):
            raise TrainingCompatibilityError(
                "SMOTE requires finite, non-missing numerical features. Configure missing value "
                "imputation before applying SMOTE."
            )
        k = int(config.k_neighbors)
        if min_count <= k:
            raise TrainingCompatibilityError(
                f"SMOTE with k_neighbors={k} requires more than {k} minority training samples "
                f"(found {min_count}). Reduce k_neighbors or use 'class_weight'."
            )
        target_total = max_count * len(uniq)
        if (
            target_total > MAX_RESAMPLED_ROWS
            or target_total > n_before * MAX_SYNTHETIC_SAMPLE_MULTIPLIER
        ):
            raise TrainingCompatibilityError(
                f"SMOTE would expand training data from {n_before:,} to {target_total:,} rows, "
                "exceeding synthetic sample safety limits. Use 'class_weight' instead."
            )

        synthetic_X_parts: list[np.ndarray] = [X_dense]
        synthetic_y_parts: list[np.ndarray] = [y_arr]

        for cls_id, cls_cnt in zip(uniq, cnts, strict=True):
            n_needed = max_count - int(cls_cnt)
            if n_needed <= 0:
                continue
            cls_X = X_dense[y_arr == cls_id]
            nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
            nn.fit(cls_X)
            neighbors = nn.kneighbors(cls_X, return_distance=False)[:, 1:]  # exclude self

            base_choices = rng.integers(0, len(cls_X), size=n_needed)
            nbr_slots = rng.integers(0, k, size=n_needed)
            nbr_indices = neighbors[base_choices, nbr_slots]
            lambdas = rng.uniform(0.0, 1.0, size=(n_needed, 1))
            synth = cls_X[base_choices] + lambdas * (cls_X[nbr_indices] - cls_X[base_choices])
            synthetic_X_parts.append(synth)
            synthetic_y_parts.append(np.full(n_needed, int(cls_id), dtype=int))

        X_combined = _stack_rows(synthetic_X_parts)
        y_combined = np.concatenate(synthetic_y_parts)
        perm = rng.permutation(len(y_combined))
        X_out = _slice_rows(X_combined, perm)
        y_out = y_combined[perm]

    else:
        raise TrainingCompatibilityError(f"Unsupported imbalance strategy '{strategy}'.")

    return (
        X_out,
        y_out,
        {
            "strategy": strategy,
            "applied_resampling": True,
            "rows_before": n_before,
            "rows_after": int(len(y_out)),
            "class_counts_before": counts_before,
            "class_counts_after": _class_counts(y_out),
            "training_only_verified": True,
        },
    )


def build_training_resampler(
    config: ClassImbalanceConfig,
    *,
    random_state: int = 42,
    has_categorical_features: bool = False,
) -> Callable[[Any, np.ndarray], tuple[Any, np.ndarray, dict[str, Any]]] | None:
    """Return a training-only resampling callable for `ClassificationTrainingPipeline.fit()`."""
    if config.strategy in ("none", "class_weight"):
        return None

    def _resample(X_tr: Any, y_tr: np.ndarray) -> tuple[Any, np.ndarray, dict[str, Any]]:
        return apply_training_resampling(
            X_tr,
            y_tr,
            config,
            random_state=random_state,
            has_categorical_features=has_categorical_features,
        )

    return _resample
