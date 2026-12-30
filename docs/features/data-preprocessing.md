# Data Preprocessing & Feature Engineering (`AML-040` / Milestone 4)

OpenAutoML provides a leakage-safe, reproducible Data Preprocessing & Feature Engineering workspace (`#/datasets/<dataset_id>/preprocessing`) that prepares tabular datasets for future machine learning workflows while keeping every original uploaded dataset immutable on disk.

---

## 1. Core Concepts & Data Leakage Prevention

OpenAutoML strictly distinguishes four concepts:

1. **Preprocessing Configuration (`PreprocessingConfig`):** A schema-versioned (`1.0`), JSON-serializable declarative specification of selected/excluded features, optional protected `target_column`, and ordered allowlisted steps persisted in SQLite (`preprocessing_configurations`).
2. **Exploratory Preview:** An isolated, bounded before-and-after inspection (`max_sample_rows <= 2,000`, `display_rows <= 25`) whose estimated parameters are **discarded immediately** and never saved or reused for training.
3. **Fitted Preprocessing Pipeline (`TabularPreprocessor`):** A reusable `scikit-learn` `Pipeline` wrapper (`build`, `fit`, `transform`, `fit_transform`, `get_feature_names_out`, `get_inference_contract`) designed so future training and cross-validation (Milestone 5) fit fresh instances strictly on training splits/folds.
4. **Transformed Data Artifact:** Derived feature matrices produced without modifying `storage/datasets/`.

### Three-Stage Pipeline Architecture
- **Stage A — Row-Level Preparation (Training/Dataset Scope Only):** `drop_duplicates`, `drop_missing_rows`, `drop_missing_target`, and training-only `remove_outlier_rows` run via `prepare_training_rows(df, config)` jointly on `(X, y)` so labels never misalign and validation/test/inference rows are never automatically dropped.
- **Stage B — Deterministic Schema & Feature Engineering:** Column include/exclude/rename, validated type conversions (`numerical`, `categorical`, `boolean`, `datetime`, `text`), datetime part extraction, interactions, safe zero-guarded ratios, and explicit category grouping.
- **Stage C — Learnable Feature Preprocessing (Fit on Training Data Only):** Imputation (`impute_mean`, `impute_median`, `impute_most_frequent`, `impute_constant`, `add_missing_indicator`, `drop_missing_columns`), outlier treatment (`iqr_clip`, `manual_clip`, `zscore_flag`), binning (`numeric_binning`), bounded polynomials (`polynomial_features`), rare category grouping (`rare_category_group`), domain-validated numerical transforms (`log_transform`, `log1p_transform`, `sqrt_transform`, `yeo_johnson`, `box_cox`, `clip_values`), categorical encoding (`one_hot_encode`, `ordinal_encode`), and numerical scaling (`standard_scale`, `minmax_scale`, `robust_scale`, `maxabs_scale`, `no_scaling`).

---

## 2. Canonical Stage Order & Target Protection

Steps execute in strict dependency order:
`column_management (10)` → `duplicates (20)` → `missing_values (30)` → `outliers (40)` → `feature_engineering (50)` → `transformations (60)` → `encoding (70)` → `scaling (80)`.

- When `target_column` is set, feature-level transformations, imputation, scaling, encoding, renaming, and exclusion are blocked from mutating it. Only `drop_missing_target` may act on missing targets during Stage A training preparation.

---

## 3. Automatic & Manual Modes

- **Automatic Mode:** Deterministic, rule-based recommendations (`generate_preprocessing_recommendations`) classify suggestions as `safe_recommendation`, `exploratory_warning`, or `potentially_destructive`. Destructive actions (dropping duplicates/columns/rows or clipping outliers) are **never** auto-enabled.
- **Manual Mode & Visual Pipeline:** Users add allowlisted steps, select columns, configure JSON parameters, toggle/remove/reorder within stages, validate against live dataset schema, preview before-and-after impacts, save versioned configurations (`v1`, `v2`, ...), and export/import portable `.json` configurations.

---

## 4. Resource Limits & Security Safeguards

- Max steps per config: `30`
- Max generated features: `500`; max dense one-hot allocation: `5,000,000` cells; max one-hot categories/col: `50`
- Max polynomial degree: `3` across at most `5` columns; max interaction/ratio pairs: `15`; max binning bins: `20`
- Max JSON config import size: `256 KiB` — `.pkl`, `.pickle`, `.joblib`, binary NUL bytes, non-finite JSON constants, and non-allowlisted operations are rejected.
- Zero `eval`/`exec`/`compile`/arbitrary Python expressions anywhere in `backend/app/ml_engine/preprocessing/`.
