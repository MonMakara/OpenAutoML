"""Deterministic, rule-based automatic preprocessing recommendations (zero paid AI APIs)."""

from typing import Any

import pandas as pd

from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.eda.outliers import compute_outlier_analysis
from app.ml_engine.preprocessing.column_management import detect_identifier_candidates
from app.ml_engine.preprocessing.common import STEP_STAGE_ORDER
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig


def generate_preprocessing_recommendations(
    df: pd.DataFrame,
    *,
    dataset_id: str | None = None,
    dataset_checksum: str | None = None,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Generate transparent, deterministic preprocessing recommendations and a safe starter config.

    Never auto-enables destructive actions (row dropping, column dropping, outlier removal,
    correlated feature removal, or class balancing).
    """
    profile = analyze_dataset(df)
    recommendations: list[dict[str, Any]] = []
    starter_steps: list[PreprocessingStepConfig] = []

    feature_cols = [c for c in profile["columns"] if c["name"] != target_column]
    target_meta = next((c for c in profile["columns"] if c["name"] == target_column), None)

    # 1. Potential identifier columns (advisory / potentially destructive -> NOT auto-enabled).
    id_candidates = detect_identifier_candidates(df, target_column=target_column)
    if id_candidates:
        id_names = [c["column"] for c in id_candidates]
        recommendations.append(
            {
                "id": "rec_exclude_identifiers",
                "classification": "potentially_destructive",
                "columns": id_names,
                "condition": "Potential identifier column(s) with >= 95% unique values.",
                "supporting_statistics": {
                    c["column"]: {
                        "unique_ratio": c["unique_ratio"],
                        "unique_count": c["unique_count"],
                    }
                    for c in id_candidates
                },
                "suggested_step": {
                    "id": "rec_step_exclude_ids",
                    "category": "column_management",
                    "operation": "exclude_columns",
                    "columns": id_names,
                    "params": {},
                    "enabled": False,
                    "name": "Exclude potential identifier columns",
                },
                "reason": "Identifiers usually do not generalize to unseen samples and can cause memorization.",
                "potential_disadvantages": (
                    "Excluding a column removes it completely; confirm it is truly an ID and not a useful feature."
                ),
                "configurable_parameters": {"columns": id_names},
                "auto_enabled": False,
            }
        )

    # 2. Constant columns (advisory / potentially destructive -> NOT auto-enabled).
    constant_cols = [c["name"] for c in feature_cols if c["is_constant"]]
    if constant_cols:
        recommendations.append(
            {
                "id": "rec_exclude_constants",
                "classification": "potentially_destructive",
                "columns": constant_cols,
                "condition": "Zero-variance (constant) feature column(s) detected.",
                "supporting_statistics": {"constant_column_count": len(constant_cols)},
                "suggested_step": {
                    "id": "rec_step_exclude_const",
                    "category": "column_management",
                    "operation": "exclude_columns",
                    "columns": constant_cols,
                    "params": {},
                    "enabled": False,
                    "name": "Exclude constant columns",
                },
                "reason": "Columns with only one unique value carry zero variation in this dataset.",
                "potential_disadvantages": (
                    "A column constant in a small sample might vary in future data."
                ),
                "configurable_parameters": {"columns": constant_cols},
                "auto_enabled": False,
            }
        )

    # 3. Duplicate rows (potentially destructive -> NOT auto-enabled).
    if profile["duplicate_row_count"] > 0:
        recommendations.append(
            {
                "id": "rec_review_duplicates",
                "classification": "potentially_destructive",
                "columns": [],
                "condition": (
                    f"{profile['duplicate_row_count']} exact duplicate row(s) "
                    f"({profile['duplicate_row_percentage']}%) detected."
                ),
                "supporting_statistics": {
                    "duplicate_row_count": profile["duplicate_row_count"],
                    "duplicate_row_percentage": profile["duplicate_row_percentage"],
                },
                "suggested_step": {
                    "id": "rec_step_drop_dups",
                    "category": "duplicates",
                    "operation": "drop_duplicates",
                    "columns": [],
                    "params": {"keep": "first"},
                    "enabled": False,
                    "name": "Remove exact duplicate rows (keep first)",
                },
                "reason": "Accidental duplicates can leak across train/test splits and bias evaluation.",
                "potential_disadvantages": (
                    "Duplicates may be legitimate repeated events; removing them reduces sample count."
                ),
                "configurable_parameters": {"keep": ["first", "last", False], "subset": "optional"},
                "auto_enabled": False,
            }
        )

    # 4. Missing target rows (potentially destructive -> NOT auto-enabled).
    if target_meta and target_meta["missing_count"] > 0:
        recommendations.append(
            {
                "id": "rec_drop_missing_target",
                "classification": "potentially_destructive",
                "columns": [target_meta["name"]],
                "condition": (
                    f"Target column '{target_meta['name']}' has {target_meta['missing_count']} missing value(s)."
                ),
                "supporting_statistics": {
                    "missing_count": target_meta["missing_count"],
                    "missing_percentage": target_meta["missing_percentage"],
                },
                "suggested_step": {
                    "id": "rec_step_drop_missing_target",
                    "category": "missing_values",
                    "operation": "drop_missing_target",
                    "columns": [],
                    "params": {},
                    "enabled": False,
                    "name": "Drop rows with missing target",
                },
                "reason": "Supervised training generally requires labeled target values.",
                "potential_disadvantages": "Drops unlabeled rows from the training set.",
                "configurable_parameters": {},
                "auto_enabled": False,
            }
        )

    # 5. Missing numerical values -> median imputation (safe -> auto_enabled=True).
    missing_num = [
        c["name"]
        for c in feature_cols
        if c["detected_type"] == "numerical" and c["missing_count"] > 0
    ]
    if missing_num:
        step = PreprocessingStepConfig(
            id="rec_step_impute_num",
            category="missing_values",
            operation="impute_median",
            columns=missing_num,
            params={},
            enabled=True,
            name="Median imputation for numerical columns",
        )
        starter_steps.append(step)
        recommendations.append(
            {
                "id": "rec_impute_numerical",
                "classification": "safe_recommendation",
                "columns": missing_num,
                "condition": f"{len(missing_num)} numerical column(s) contain missing values.",
                "supporting_statistics": {
                    c["name"]: c["missing_percentage"]
                    for c in feature_cols
                    if c["name"] in missing_num
                },
                "suggested_step": step.model_dump(),
                "reason": "Median imputation is robust to skewness and outliers while fitting cleanly on training data.",
                "potential_disadvantages": (
                    "Reduces variance slightly and ignores relationships between features; consider adding a missingness indicator if missingness is informative."
                ),
                "configurable_parameters": {
                    "alternatives": ["impute_mean", "impute_constant", "preserve_missing"]
                },
                "auto_enabled": True,
            }
        )

    # 6. Missing categorical/boolean values -> most-frequent imputation (safe -> auto_enabled=True).
    missing_cat = [
        c["name"]
        for c in feature_cols
        if c["detected_type"] in ("categorical", "boolean", "text") and c["missing_count"] > 0
    ]
    if missing_cat:
        step = PreprocessingStepConfig(
            id="rec_step_impute_cat",
            category="missing_values",
            operation="impute_most_frequent",
            columns=missing_cat,
            params={},
            enabled=True,
            name="Most-frequent imputation for categorical columns",
        )
        starter_steps.append(step)
        recommendations.append(
            {
                "id": "rec_impute_categorical",
                "classification": "safe_recommendation",
                "columns": missing_cat,
                "condition": f"{len(missing_cat)} categorical/boolean column(s) contain missing values.",
                "supporting_statistics": {
                    c["name"]: c["missing_percentage"]
                    for c in feature_cols
                    if c["name"] in missing_cat
                },
                "suggested_step": step.model_dump(),
                "reason": "Most-frequent imputation fills missing entries using training-set mode without inventing unseen categories.",
                "potential_disadvantages": (
                    "Over-represents the majority category when missing rates are high; constant 'Missing' fill may be preferred."
                ),
                "configurable_parameters": {
                    "alternatives": ["impute_constant", "preserve_missing"]
                },
                "auto_enabled": True,
            }
        )

    # 7. Outlier investigation (exploratory warning -> NOT auto-enabled).
    num_feature_names = [c["name"] for c in feature_cols if c["detected_type"] == "numerical"]
    if num_feature_names:
        outlier_report = compute_outlier_analysis(df, columns=num_feature_names, method="iqr")
        flagged_out = [
            c["column"]
            for c in outlier_report["columns"]
            if c.get("iqr") and c["iqr"].get("applicable") and c["iqr"]["outlier_percentage"] >= 5.0
        ]
        if flagged_out:
            recommendations.append(
                {
                    "id": "rec_investigate_outliers",
                    "classification": "exploratory_warning",
                    "columns": flagged_out,
                    "condition": f"{len(flagged_out)} numerical column(s) have >= 5% IQR outlier candidates.",
                    "supporting_statistics": {
                        c["column"]: c["iqr"]["outlier_percentage"]
                        for c in outlier_report["columns"]
                        if c["column"] in flagged_out
                    },
                    "suggested_step": {
                        "id": "rec_step_iqr_clip",
                        "category": "outliers",
                        "operation": "iqr_clip",
                        "columns": flagged_out,
                        "params": {"multiplier": 1.5},
                        "enabled": False,
                        "name": "Clip numerical outliers via training IQR fences",
                    },
                    "reason": "Extreme values can distort linear and distance-based models.",
                    "potential_disadvantages": (
                        "Extreme values may be legitimate domain events; clipping compresses tail information."
                    ),
                    "configurable_parameters": {
                        "multiplier": 1.5,
                        "alternatives": ["preserve_outliers", "zscore_flag"],
                    },
                    "auto_enabled": False,
                }
            )

    # 8. Datetime columns -> datetime feature extraction (safe -> auto_enabled=True).
    dt_cols = [c["name"] for c in feature_cols if c["detected_type"] == "datetime"]
    if dt_cols:
        step = PreprocessingStepConfig(
            id="rec_step_extract_dates",
            category="feature_engineering",
            operation="extract_datetime_features",
            columns=dt_cols,
            params={
                "parts": ["year", "month", "day", "day_of_week", "quarter", "is_weekend"],
                "drop_original": True,
            },
            enabled=True,
            name="Extract calendar features from datetime columns",
        )
        starter_steps.append(step)
        recommendations.append(
            {
                "id": "rec_datetime_features",
                "classification": "safe_recommendation",
                "columns": dt_cols,
                "condition": f"{len(dt_cols)} datetime column(s) detected.",
                "supporting_statistics": {"datetime_columns": dt_cols},
                "suggested_step": step.model_dump(),
                "reason": "Standard tabular estimators cannot consume raw timestamp strings directly.",
                "potential_disadvantages": "Increases column count; cyclical seasonality may need further engineering.",
                "configurable_parameters": {
                    "parts": ["year", "month", "day", "day_of_week", "quarter", "is_weekend"]
                },
                "auto_enabled": True,
            }
        )

    # 9. High-cardinality categoricals (exploratory warning) & One-hot encoding (safe).
    cat_cols = [
        c
        for c in feature_cols
        if c["detected_type"] in ("categorical", "boolean")
        and c["name"] not in {x["column"] for x in id_candidates}
    ]
    high_card = [c["name"] for c in cat_cols if c["unique_count"] > 20]
    if high_card:
        recommendations.append(
            {
                "id": "rec_high_cardinality",
                "classification": "exploratory_warning",
                "columns": high_card,
                "condition": f"{len(high_card)} categorical column(s) exceed 20 unique values.",
                "supporting_statistics": {
                    c["name"]: c["unique_count"] for c in cat_cols if c["name"] in high_card
                },
                "suggested_step": {
                    "id": "rec_step_rare_group",
                    "category": "feature_engineering",
                    "operation": "rare_category_group",
                    "columns": high_card,
                    "params": {"min_frequency_pct": 5.0, "other_label": "Other"},
                    "enabled": False,
                    "name": "Group rare categories into 'Other'",
                },
                "reason": "One-hot encoding high-cardinality fields creates many sparse columns.",
                "potential_disadvantages": "Grouping rare categories merges distinct labels into a single bucket.",
                "configurable_parameters": {"min_frequency_pct": 5.0},
                "auto_enabled": False,
            }
        )

    encodable_cats = [c["name"] for c in cat_cols if not c["is_constant"]]
    if encodable_cats:
        step = PreprocessingStepConfig(
            id="rec_step_ohe",
            category="encoding",
            operation="one_hot_encode",
            columns=encodable_cats,
            params={"max_categories": 20, "handle_unknown": "ignore"},
            enabled=True,
            name="One-hot encode categorical features",
        )
        starter_steps.append(step)
        recommendations.append(
            {
                "id": "rec_one_hot_encode",
                "classification": "safe_recommendation",
                "columns": encodable_cats,
                "condition": f"{len(encodable_cats)} categorical/boolean feature column(s) ready for encoding.",
                "supporting_statistics": {
                    c["name"]: c["unique_count"] for c in cat_cols if c["name"] in encodable_cats
                },
                "suggested_step": step.model_dump(),
                "reason": "One-hot encoding avoids introducing artificial numerical ordering among nominal categories.",
                "potential_disadvantages": "Increases dimensionality; max_categories cap groups long tails.",
                "configurable_parameters": {"max_categories": 20, "handle_unknown": "ignore"},
                "auto_enabled": True,
            }
        )

    # 10. Numerical scaling (safe recommendation -> auto_enabled=True with tree-model caveat).
    scalable_nums = [
        c["name"]
        for c in feature_cols
        if c["detected_type"] == "numerical" and not c["is_constant"]
    ]
    if scalable_nums:
        step = PreprocessingStepConfig(
            id="rec_step_standard_scale",
            category="scaling",
            operation="standard_scale",
            columns=scalable_nums,
            params={},
            enabled=True,
            name="Standardize numerical features (StandardScaler)",
        )
        starter_steps.append(step)
        recommendations.append(
            {
                "id": "rec_numerical_scaling",
                "classification": "safe_recommendation",
                "columns": scalable_nums,
                "condition": f"{len(scalable_nums)} non-constant numerical column(s) available for scaling.",
                "supporting_statistics": {"numerical_column_count": len(scalable_nums)},
                "suggested_step": step.model_dump(),
                "reason": "Helpful for KNN, SVM, Logistic/Ridge Regression, and gradient-based models.",
                "potential_disadvantages": (
                    "Tree-based models often do not require scaling, and scaled values are no longer in original units."
                ),
                "configurable_parameters": {
                    "alternatives": ["minmax_scale", "robust_scale", "maxabs_scale", "no_scaling"]
                },
                "auto_enabled": True,
            }
        )

    # Sort starter steps strictly by dependency stage order.
    starter_steps.sort(key=lambda s: STEP_STAGE_ORDER[s.category])

    suggested_config = PreprocessingConfig(
        name="Recommended Starter Preprocessing",
        description="Safe, non-destructive starter configuration generated from dataset profiling.",
        dataset_id=dataset_id,
        dataset_checksum=dataset_checksum,
        target_column=target_column,
        steps=starter_steps,
    )

    counts = {
        "safe_recommendation": sum(
            1 for r in recommendations if r["classification"] == "safe_recommendation"
        ),
        "exploratory_warning": sum(
            1 for r in recommendations if r["classification"] == "exploratory_warning"
        ),
        "potentially_destructive": sum(
            1 for r in recommendations if r["classification"] == "potentially_destructive"
        ),
    }

    return {
        "total_recommendations": len(recommendations),
        "counts_by_classification": counts,
        "recommendations": recommendations,
        "suggested_config": suggested_config.model_dump(),
        "disclaimer": (
            "Recommendations are deterministic heuristics based on dataset profiling. "
            "Destructive actions (dropping rows/columns or clipping outliers) are never "
            "auto-enabled. Recommended preprocessing does not guarantee higher model accuracy."
        ),
    }
