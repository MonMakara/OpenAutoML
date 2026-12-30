"""Leakage-safe categorical encoding (OneHotEncoder and OrdinalEncoder, never LabelEncoder)."""

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from app.ml_engine.preprocessing.common import (
    MAX_GENERATED_FEATURES,
    MAX_ONEHOT_CARDINALITY,
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
)

_MISSING_SENTINEL = "__MISSING__"
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_]+")
MAX_DENSE_ONEHOT_CELLS = 5_000_000


def _sanitize_token(value: Any) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(value).strip()).strip("_")
    return cleaned[:40] if cleaned else "val"


class CategoricalEncoderTransformer(BaseEstimator, TransformerMixin):
    """Leakage-safe One-Hot and Ordinal encoder preserving DataFrame column names.

    Categories are learned exclusively during `fit(X_train)` and applied deterministically
    during `transform(X)`. Unknown categories at inference time never crash transformation.
    """

    def __init__(
        self,
        operation: str,
        columns: list[str],
        *,
        max_categories: int = 20,
        handle_unknown: str = "ignore",
        drop: str | None = None,
        categories: dict[str, list[str]] | None = None,
        unknown_value: int = -1,
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns
        self.max_categories = max_categories
        self.handle_unknown = handle_unknown
        self.drop = drop
        self.categories = categories
        self.unknown_value = unknown_value
        self.target_column = target_column

    def _prepare_frame(self, X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        data: dict[str, list[str]] = {}
        for col in cols:
            series = X[col]
            data[col] = [_MISSING_SENTINEL if pd.isna(v) else str(v) for v in series.tolist()]
        return pd.DataFrame(data, index=X.index)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoricalEncoderTransformer":
        del y
        if self.target_column and self.target_column in self.columns:
            raise PreprocessingCompatibilityError(
                f"Protected target column '{self.target_column}' cannot be encoded as an input feature."
            )
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Encoding column(s) not found in DataFrame: {', '.join(missing)}."
            )

        self.warnings_: list[str] = []
        self.generated_columns_: list[str] = []
        self.source_mapping_: dict[str, list[str]] = {}
        self.input_columns_: list[str] = list(self.columns)

        prep = self._prepare_frame(X, self.input_columns_)

        # Emit high-cardinality & identifier-like warnings.
        for col in self.input_columns_:
            non_null = X[col].dropna()
            n_valid = len(non_null)
            n_unique = int(non_null.nunique())
            if n_valid >= 20 and (n_unique / n_valid) >= 0.9:
                self.warnings_.append(
                    f"Column '{col}' has {n_unique} unique values across {n_valid} rows and "
                    "resembles an identifier; consider excluding it rather than encoding."
                )
            elif self.operation == "one_hot_encode" and n_unique > self.max_categories:
                self.warnings_.append(
                    f"Column '{col}' has {n_unique} categories (> max_categories={self.max_categories}); "
                    "infrequent categories will be grouped automatically."
                )

        if self.operation == "one_hot_encode":
            if self.max_categories < 2 or self.max_categories > MAX_ONEHOT_CARDINALITY:
                raise PreprocessingConfigError(
                    f"max_categories must be between 2 and {MAX_ONEHOT_CARDINALITY}."
                )
            if self.handle_unknown not in ("ignore", "infrequent_if_exist"):
                raise PreprocessingConfigError(
                    "handle_unknown must be 'ignore' or 'infrequent_if_exist'."
                )
            self.encoder_ = OneHotEncoder(
                sparse_output=False,
                handle_unknown=self.handle_unknown,
                max_categories=self.max_categories,
                drop=self.drop if self.drop in ("first", "if_binary") else None,
                dtype=np.float64,
            )
            self.encoder_.fit(prep)

            raw_names = list(self.encoder_.get_feature_names_out(self.input_columns_))
            if len(raw_names) > MAX_GENERATED_FEATURES:
                raise PreprocessingConfigError(
                    f"One-hot encoding would generate {len(raw_names)} features, exceeding "
                    f"limit ({MAX_GENERATED_FEATURES}). Lower max_categories or exclude high-cardinality columns."
                )

            # Build deterministic unique column names and original->generated mapping.
            used_names: set[str] = set()
            final_names: list[str] = []
            for col in self.input_columns_:
                self.source_mapping_[col] = []

            for raw in raw_names:
                matched_src = next(
                    (c for c in self.input_columns_ if raw.startswith(f"{c}_")),
                    self.input_columns_[0],
                )
                suffix = raw[len(matched_src) + 1 :]
                candidate = f"{matched_src}__{_sanitize_token(suffix)}"
                idx = 2
                unique_name = candidate
                while unique_name in used_names:
                    unique_name = f"{candidate}_{idx}"
                    idx += 1
                used_names.add(unique_name)
                final_names.append(unique_name)
                self.source_mapping_[matched_src].append(unique_name)

            self.generated_columns_ = final_names
            return self

        if self.operation == "ordinal_encode":
            cat_lists: list[list[str]] = []
            for col in self.input_columns_:
                if self.categories and col in self.categories:
                    ordered = list(dict.fromkeys(str(v) for v in self.categories[col]))
                    if _MISSING_SENTINEL not in ordered:
                        ordered.append(_MISSING_SENTINEL)
                    cat_lists.append(ordered)
                else:
                    learned = sorted(prep[col].unique().tolist())
                    if _MISSING_SENTINEL not in learned:
                        learned.append(_MISSING_SENTINEL)
                    cat_lists.append(learned)
                    self.warnings_.append(
                        f"Column '{col}' ordinal-encoded in alphabetical order; verify that an "
                        "ordering relationship makes domain sense."
                    )

            self.encoder_ = OrdinalEncoder(
                categories=cat_lists,
                handle_unknown="use_encoded_value",
                unknown_value=int(self.unknown_value),
                dtype=np.float64,
            )
            self.encoder_.fit(prep)
            self.generated_columns_ = list(self.input_columns_)
            for col in self.input_columns_:
                self.source_mapping_[col] = [col]
            return self

        raise PreprocessingConfigError(f"Unsupported encoding operation '{self.operation}'.")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        prep = self._prepare_frame(out, self.input_columns_)
        encoded = self.encoder_.transform(prep)

        if self.operation == "one_hot_encode":
            estimated_cells = len(out) * len(self.generated_columns_)
            if estimated_cells > MAX_DENSE_ONEHOT_CELLS:
                raise PreprocessingConfigError(
                    f"Dense one-hot expansion ({len(out):,} rows × {len(self.generated_columns_)} "
                    f"cols = {estimated_cells:,} cells) exceeds memory safeguard "
                    f"({MAX_DENSE_ONEHOT_CELLS:,} cells). Reduce max_categories or exclude high-cardinality columns."
                )
            enc_df = pd.DataFrame(encoded, columns=self.generated_columns_, index=out.index)
            # Replace original encoded columns cleanly in deterministic order.
            remaining = out.drop(columns=self.input_columns_)
            return pd.concat([remaining, enc_df], axis=1)

        if self.operation == "ordinal_encode":
            for idx, col in enumerate(self.input_columns_):
                out[col] = encoded[:, idx]
            return out

        return out

    def get_feature_names_out(self) -> list[str]:
        return list(self.generated_columns_)
