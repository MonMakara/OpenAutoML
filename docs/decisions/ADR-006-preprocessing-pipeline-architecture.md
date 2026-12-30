# ADR-006: Data Preprocessing & Feature Engineering Architecture

- **Status:** Accepted
- **Date:** 2026-12-30
- **Task:** `AML-040` (Milestone 4)

---

## Context

OpenAutoML needs a configurable, reproducible, beginner-friendly preprocessing and feature engineering system that prepares tabular datasets for future ML training (Milestone 5) while guaranteeing zero data leakage, strict original dataset preservation, and security against arbitrary code execution.

---

## Decision

### 1. Four Strictly Distinct Concepts
1. **Preprocessing Configuration:** A declarative, schema-versioned JSON specification (`PreprocessingConfig`) of selected/excluded columns, optional protected `target_column`, and ordered allowlisted transformation steps. Stored in SQLite (`preprocessing_configurations`) and safely exportable/importable as JSON.
2. **Exploratory Preprocessing Preview:** A bounded, ephemeral before-and-after inspection computed on demand (deterministically sampled when rows exceed `MAX_PREVIEW_ROWS_SAMPLE = 2,000`). Any parameters estimated during preview are **discarded immediately** and never persisted or reused as training pipelines.
3. **Fitted Preprocessing Pipeline (`TabularPreprocessor`):** A scikit-learn-compatible builder (`build`, `fit`, `transform`, `fit_transform`, `get_feature_names_out`) wrapping `Pipeline` and `ColumnTransformer`. During future ML training and cross-validation, each training split/fold fits a fresh instance exclusively on `X_train`.
4. **Transformed Data Artifact:** Output feature matrix / DataFrame produced by transforming data through a fitted pipeline (never overwriting the original uploaded CSV/XLSX in `storage/datasets/`).

### 2. Three-Stage Pipeline Boundary (Preventing `X`/`y` Misalignment & Leakage)
- **Stage A — Row-Level Preparation (Training/Dataset Scope Only):** Duplicate handling, explicit missing-row removal, missing-target handling, and optional training-only outlier row filtering run **outside** `scikit-learn` feature transformers on `(X, y)` jointly so indices stay aligned. Row removal is **never** applied automatically to validation, test, or inference rows.
- **Stage B — Deterministic Schema & Feature Engineering:** Column include/exclude/rename, validated type conversions, datetime decomposition, numerical ratios/interactions/binning, categorical grouping, and missingness indicators.
- **Stage C — Learnable Feature Preprocessing (Fit on Training Data Only):** Imputation (`SimpleImputer`), learned IQR clipping, categorical encoding (`OneHotEncoder`, `OrdinalEncoder`), numerical power transforms (`PowerTransformer` Yeo-Johnson/Box-Cox), polynomial features (`PolynomialFeatures`), and numerical scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`).

### 3. Dependency & Security Choices
- **Zero new dependencies:** Uses existing `scikit-learn 1.10.0`, `scipy 1.18.1`, `pandas 3.1.2`, `numpy 2.6.0`, `sqlalchemy 2.1.10`, and `alembic 1.20.1` (all verified on Python 3.14.4).
- **Allowlisted operations only:** No user-supplied Python expressions, `eval`, `exec`, or untrusted `pickle`/`joblib` configuration imports.
- **Target protection:** When `target_column` is specified, feature transformations, imputation, scaling, and encoding cannot silently mutate or drop the target column.
- **Sparse matrix safety:** High-cardinality one-hot outputs respect strict feature expansion caps (`MAX_GENERATED_FEATURES = 500`, `MAX_ONEHOT_CARDINALITY = 50`) and avoid unbounded dense allocations.

---

## Consequences

- Future Milestone 5 (ML training & cross-validation) can directly call `build_preprocessing_pipeline(config)` inside each training fold with zero leakage and full reproducibility.
- Original uploaded datasets remain immutable on disk across all preprocessing operations.
