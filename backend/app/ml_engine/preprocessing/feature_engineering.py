"""Leakage-safe, deterministic feature engineering with strict feature-explosion bounds."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures

from app.ml_engine.preprocessing.common import (
    MAX_BINNING_BINS,
    MAX_GENERATED_FEATURES,
    MAX_INTERACTION_PAIRS,
    MAX_POLY_COLUMNS,
    MAX_POLY_DEGREE,
    MIN_BINNING_BINS,
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
)

VALID_DATETIME_PARTS = ("year", "month", "day", "day_of_week", "quarter", "is_weekend")
VALID_INTERACTION_OPS = ("multiply", "add", "subtract")


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Allowlisted, deterministic, leakage-safe feature engineering transformer.

    Never evaluates arbitrary user code, respects `MAX_GENERATED_FEATURES`,
    and tracks original-to-generated feature provenance in `source_mapping_`.
    """

    def __init__(
        self,
        operation: str,
        columns: list[str] | None = None,
        *,
        params: dict[str, Any] | None = None,
        target_column: str | None = None,
    ) -> None:
        self.operation = operation
        self.columns = columns or []
        self.params = params or {}
        self.target_column = target_column

    def _guard_columns(self, X: pd.DataFrame, cols: list[str]) -> None:
        if self.target_column and self.target_column in cols:
            raise PreprocessingCompatibilityError(
                f"Protected target column '{self.target_column}' cannot be used in feature engineering."
            )
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise PreprocessingCompatibilityError(
                f"Feature engineering column(s) not found: {', '.join(missing)}."
            )

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineeringTransformer":
        del y
        self.generated_columns_: list[str] = []
        self.source_mapping_: dict[str, list[str]] = {}
        self.warnings_: list[str] = []
        self.bin_edges_: dict[str, np.ndarray] = {}
        self.frequent_categories_: dict[str, set[str]] = {}
        self.poly_: PolynomialFeatures | None = None
        self.poly_names_: list[str] = []

        op = self.operation
        p = self.params

        if op == "extract_datetime_features":
            self._guard_columns(X, self.columns)
            parts = p.get("parts") or list(VALID_DATETIME_PARTS)
            invalid = [pt for pt in parts if pt not in VALID_DATETIME_PARTS]
            if invalid:
                raise PreprocessingConfigError(f"Unsupported datetime parts: {', '.join(invalid)}.")
            self.parts_ = list(dict.fromkeys(parts))
            for col in self.columns:
                created = [f"{col}__{part}" for part in self.parts_]
                self.source_mapping_[col] = created
                self.generated_columns_.extend(created)

        elif op == "numeric_binning":
            self._guard_columns(X, self.columns)
            n_bins = int(p.get("n_bins", 5))
            strategy = str(p.get("strategy", "quantile"))
            if n_bins < MIN_BINNING_BINS or n_bins > MAX_BINNING_BINS:
                raise PreprocessingConfigError(
                    f"n_bins must be between {MIN_BINNING_BINS} and {MAX_BINNING_BINS}."
                )
            if strategy not in ("uniform", "quantile"):
                raise PreprocessingConfigError("strategy must be 'uniform' or 'quantile'.")
            for col in self.columns:
                arr = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float, copy=True)
                finite = arr[np.isfinite(arr)]
                if finite.size < 2 or float(np.min(finite)) == float(np.max(finite)):
                    self.bin_edges_[col] = np.array([], dtype=float)
                    self.warnings_.append(
                        f"Column '{col}' has insufficient variance for binning; bin index defaults to 0."
                    )
                elif strategy == "uniform":
                    edges = np.linspace(float(np.min(finite)), float(np.max(finite)), n_bins + 1)
                    self.bin_edges_[col] = np.unique(edges)
                else:
                    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
                    edges = np.unique(np.percentile(finite, quantiles))
                    self.bin_edges_[col] = edges
                out_col = f"{col}__bin"
                self.source_mapping_[col] = [out_col]
                self.generated_columns_.append(out_col)

        elif op == "numeric_interactions":
            pairs = p.get("pairs") or []
            if not pairs or len(pairs) > MAX_INTERACTION_PAIRS:
                raise PreprocessingConfigError(
                    f"numeric_interactions requires 1..{MAX_INTERACTION_PAIRS} pairs."
                )
            referenced: list[str] = []
            for pair in pairs:
                left = pair.get("left")
                right = pair.get("right")
                iop = pair.get("op", "multiply")
                if not left or not right or iop not in VALID_INTERACTION_OPS:
                    raise PreprocessingConfigError(
                        "Each interaction pair requires 'left', 'right', and op in multiply/add/subtract."
                    )
                referenced.extend([left, right])
                new_col = f"{left}__{iop}__{right}"
                self.generated_columns_.append(new_col)
                self.source_mapping_.setdefault(left, []).append(new_col)
                self.source_mapping_.setdefault(right, []).append(new_col)
            self._guard_columns(X, list(dict.fromkeys(referenced)))

        elif op == "numeric_ratios":
            ratios = p.get("ratios") or []
            if not ratios or len(ratios) > MAX_INTERACTION_PAIRS:
                raise PreprocessingConfigError(
                    f"numeric_ratios requires 1..{MAX_INTERACTION_PAIRS} ratio definitions."
                )
            referenced = []
            for spec in ratios:
                num = spec.get("numerator")
                den = spec.get("denominator")
                if not num or not den:
                    raise PreprocessingConfigError(
                        "Each ratio requires 'numerator' and 'denominator'."
                    )
                referenced.extend([num, den])
                new_col = f"{num}__div__{den}"
                self.generated_columns_.append(new_col)
                self.source_mapping_.setdefault(num, []).append(new_col)
                self.source_mapping_.setdefault(den, []).append(new_col)
            self._guard_columns(X, list(dict.fromkeys(referenced)))

        elif op == "polynomial_features":
            self._guard_columns(X, self.columns)
            degree = int(p.get("degree", 2))
            interaction_only = bool(p.get("interaction_only", False))
            if degree < 2 or degree > MAX_POLY_DEGREE:
                raise PreprocessingConfigError(
                    f"polynomial_features degree must be between 2 and {MAX_POLY_DEGREE}."
                )
            if not self.columns or len(self.columns) > MAX_POLY_COLUMNS:
                raise PreprocessingConfigError(
                    f"polynomial_features requires 1..{MAX_POLY_COLUMNS} columns."
                )
            poly = PolynomialFeatures(
                degree=degree,
                include_bias=False,
                interaction_only=interaction_only,
            )
            sample = np.zeros((1, len(self.columns)), dtype=float)
            poly.fit(sample)
            raw_names = list(poly.get_feature_names_out(self.columns))
            # Skip degree-1 original terms so we only append newly generated higher-order terms.
            new_indices = [i for i, name in enumerate(raw_names) if name not in self.columns]
            new_names = [
                f"poly__{raw_names[i].replace(' ', '__x__').replace('^', '_pow')}"
                for i in new_indices
            ]
            if len(new_names) > MAX_GENERATED_FEATURES:
                raise PreprocessingConfigError(
                    f"Polynomial expansion exceeds limit ({MAX_GENERATED_FEATURES})."
                )
            self.poly_ = poly
            self.poly_new_indices_ = new_indices
            self.poly_names_ = new_names
            self.generated_columns_ = list(new_names)
            for col in self.columns:
                self.source_mapping_[col] = list(new_names)

        elif op == "category_group":
            self._guard_columns(X, self.columns)
            groups = p.get("groups")
            if not isinstance(groups, dict) or not groups:
                raise PreprocessingConfigError(
                    "category_group requires a non-empty 'groups' mapping {group_name: [values]}."
                )
            for col in self.columns:
                self.source_mapping_[col] = [col]

        elif op == "rare_category_group":
            self._guard_columns(X, self.columns)
            min_pct = float(p.get("min_frequency_pct", 5.0))
            if min_pct <= 0.0 or min_pct >= 100.0:
                raise PreprocessingConfigError("min_frequency_pct must be in (0, 100).")
            for col in self.columns:
                non_null = X[col].dropna().astype(str)
                if non_null.empty:
                    self.frequent_categories_[col] = set()
                else:
                    pcts = non_null.value_counts(normalize=True) * 100.0
                    self.frequent_categories_[col] = set(pcts[pcts >= min_pct].index.tolist())
                self.source_mapping_[col] = [col]

        else:
            raise PreprocessingConfigError(f"Unsupported feature engineering operation '{op}'.")

        if len(X.columns) + len(self.generated_columns_) > MAX_GENERATED_FEATURES:
            raise PreprocessingConfigError(
                f"Total feature count would exceed configured limit ({MAX_GENERATED_FEATURES})."
            )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        op = self.operation
        p = self.params

        if op == "extract_datetime_features":
            drop_original = bool(p.get("drop_original", True))
            for col in self.columns:
                parsed = pd.to_datetime(out[col], format="mixed", errors="coerce")
                for part in self.parts_:
                    new_col = f"{col}__{part}"
                    if part == "year":
                        out[new_col] = parsed.dt.year
                    elif part == "month":
                        out[new_col] = parsed.dt.month
                    elif part == "day":
                        out[new_col] = parsed.dt.day
                    elif part == "day_of_week":
                        out[new_col] = parsed.dt.day_of_week
                    elif part == "quarter":
                        out[new_col] = parsed.dt.quarter
                    elif part == "is_weekend":
                        out[new_col] = parsed.dt.day_of_week.isin([5, 6]).where(
                            parsed.notna(), np.nan
                        )
                if drop_original:
                    out = out.drop(columns=[col])
            return out

        if op == "numeric_binning":
            for col in self.columns:
                edges = self.bin_edges_.get(col, np.array([], dtype=float))
                out_col = f"{col}__bin"
                arr = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float, copy=True)
                finite_mask = np.isfinite(arr)
                binned = np.full(len(arr), np.nan, dtype=float)
                if finite_mask.any():
                    if edges.size < 2:
                        binned[finite_mask] = 0.0
                    else:
                        interior = edges[1:-1]
                        binned[finite_mask] = np.digitize(arr[finite_mask], interior, right=False)
                out[out_col] = binned
            return out

        if op == "numeric_interactions":
            for pair in p.get("pairs") or []:
                left, right, iop = pair["left"], pair["right"], pair.get("op", "multiply")
                l_num = pd.to_numeric(out[left], errors="coerce")
                r_num = pd.to_numeric(out[right], errors="coerce")
                new_col = f"{left}__{iop}__{right}"
                if iop == "multiply":
                    res = l_num * r_num
                elif iop == "add":
                    res = l_num + r_num
                else:
                    res = l_num - r_num
                out[new_col] = res.where(np.isfinite(res), np.nan)
            return out

        if op == "numeric_ratios":
            for spec in p.get("ratios") or []:
                num, den = spec["numerator"], spec["denominator"]
                zero_fill = spec.get("zero_fill", None)
                n_arr = pd.to_numeric(out[num], errors="coerce").to_numpy(dtype=float, copy=True)
                d_arr = pd.to_numeric(out[den], errors="coerce").to_numpy(dtype=float, copy=True)
                res = np.full(len(out), np.nan, dtype=float)
                valid_div = np.isfinite(n_arr) & np.isfinite(d_arr) & (d_arr != 0.0)
                res[valid_div] = n_arr[valid_div] / d_arr[valid_div]
                if zero_fill is not None and np.isfinite(float(zero_fill)):
                    zero_mask = np.isfinite(n_arr) & np.isfinite(d_arr) & (d_arr == 0.0)
                    res[zero_mask] = float(zero_fill)
                res[~np.isfinite(res)] = np.nan
                out[f"{num}__div__{den}"] = res
            return out

        if op == "polynomial_features" and self.poly_ is not None:
            sub = pd.DataFrame(
                {c: pd.to_numeric(out[c], errors="coerce") for c in self.columns},
                index=out.index,
            )
            arr = sub.to_numpy(dtype=float, copy=True)
            finite_rows = np.all(np.isfinite(arr), axis=1)
            poly_mat = np.full((len(out), len(self.poly_names_)), np.nan, dtype=float)
            if finite_rows.any():
                transformed = self.poly_.transform(arr[finite_rows])
                poly_mat[finite_rows] = transformed[:, self.poly_new_indices_]
            for idx, col_name in enumerate(self.poly_names_):
                col_vals = poly_mat[:, idx]
                col_vals[~np.isfinite(col_vals)] = np.nan
                out[col_name] = col_vals
            return out

        if op == "category_group":
            groups = p.get("groups") or {}
            reverse_map: dict[str, str] = {}
            for group_name, raw_values in groups.items():
                for v in raw_values:
                    reverse_map[str(v)] = str(group_name)
            for col in self.columns:
                out[col] = [
                    val if pd.isna(val) else reverse_map.get(str(val), str(val))
                    for val in out[col].tolist()
                ]
            return out

        if op == "rare_category_group":
            other_label = str(p.get("other_label", "Other"))
            for col in self.columns:
                keep = self.frequent_categories_.get(col, set())
                out[col] = [
                    val if pd.isna(val) else (str(val) if str(val) in keep else other_label)
                    for val in out[col].tolist()
                ]
            return out

        return out
