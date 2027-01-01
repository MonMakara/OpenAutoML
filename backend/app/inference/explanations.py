"""Local prediction explanation integration reusing Milestone 10 XAI without refitting (Step 14)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.inference.exceptions import InferenceError
from app.inference.input_schema import PredictionInputSchema
from app.inference.input_validation import (
    build_single_row_dataframe,
    validate_single_record,
)
from app.inference.model_resolver import ResolvedModelContext
from app.ml_engine.dataset_loader import load_dataset
from app.ml_engine.exceptions import DatasetError
from app.ml_engine.explainability.artifact_context import build_artifact_context
from app.ml_engine.explainability.exceptions import ExplainabilityError
from app.ml_engine.explainability.feature_mapping import build_feature_lineage
from app.ml_engine.explainability.local_explanations import explain_local_prediction
from app.models.dataset import Dataset
from app.models.experiment import DatasetSplit
from app.services.split_manifest_store import SplitManifestStore

MAX_LOCAL_BACKGROUND_ROWS = 100


def _load_permitted_background_frame(
    *,
    db_manager: DatabaseManager,
    storage: StorageService,
    settings: Settings,
    ctx: ResolvedModelContext,
    schema: PredictionInputSchema,
    obs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Load bounded development-only background rows (never held-out test rows)."""
    if ctx.dataset_id:
        with db_manager.session_scope() as session:
            ds = session.get(Dataset, ctx.dataset_id)
            split = session.get(DatasetSplit, ctx.split_id) if ctx.split_id else None
            ds_key = ds.storage_key if ds else None
            split_key = split.manifest_storage_key if split else None
            split_sha = split.manifest_sha256 if split else None

        if ds_key and storage.exists("datasets", ds_key):
            try:
                path = storage.resolve_safe_path("datasets", ds_key)
                df = load_dataset(
                    path,
                    max_rows=settings.max_dataset_rows,
                    max_columns=settings.max_dataset_columns,
                    max_xlsx_uncompressed_bytes=settings.max_xlsx_uncompressed_mb * 1024 * 1024,
                    max_xlsx_members=settings.max_xlsx_zip_members,
                    max_xlsx_compression_ratio=settings.max_xlsx_compression_ratio,
                )
                if split_key and split_sha:
                    manifest = SplitManifestStore(storage).load_verified(
                        storage_key=split_key,
                        expected_dataset_checksum=ctx.dataset_checksum or "",
                        expected_manifest_sha256=split_sha,
                    )
                    train_indices = list(manifest.get("train_indices") or [])[
                        :MAX_LOCAL_BACKGROUND_ROWS
                    ]
                    valid_idx = [i for i in train_indices if 0 <= int(i) < len(df)]
                    if valid_idx and all(c in df.columns for c in schema.feature_names):
                        return df.iloc[valid_idx][schema.feature_names].reset_index(
                            drop=True
                        ), "training_partition"
                if all(c in df.columns for c in schema.feature_names):
                    return df.head(MAX_LOCAL_BACKGROUND_ROWS)[schema.feature_names].reset_index(
                        drop=True
                    ), "dataset_sample"
            except (StorageError, DatasetError, ValueError, KeyError):
                pass

    # Safe fallback: repeat synthetic example + observation so local linear/perturbation explainer works
    synth_df = build_single_row_dataframe(schema.build_synthetic_example(), schema)
    bg = pd.concat([synth_df, obs_df], ignore_index=True)
    return bg, "synthetic_schema_fallback"


def explain_single_prediction(
    raw_features: dict[str, Any],
    *,
    ctx: ResolvedModelContext,
    bundle: dict[str, Any],
    schema: PredictionInputSchema,
    db_manager: DatabaseManager,
    storage: StorageService,
    settings: Settings,
    method: str = "auto",
    target_class: str | None = None,
    extra_columns_policy: str = "reject_unknown",
) -> dict[str, Any]:
    """Generate a zero-refit local prediction explanation tied to the exact resolved artifact."""
    validated = validate_single_record(
        raw_features,
        schema,
        extra_columns_policy=extra_columns_policy,
        raise_on_error=True,
    )
    obs_df = build_single_row_dataframe(validated.cleaned_values, schema)

    try:
        explained_ctx = build_artifact_context(
            bundle,
            artifact_id=ctx.artifact_id,
        )
        background_df, bg_source = _load_permitted_background_frame(
            db_manager=db_manager,
            storage=storage,
            settings=settings,
            ctx=ctx,
            schema=schema,
            obs_df=obs_df,
        )
        explanation = explain_local_prediction(
            explained_ctx,
            obs_df,
            background_df,
            method=method,
            target_class=target_class,
        )
        lineage = build_feature_lineage(explained_ctx)
    except ExplainabilityError as exc:
        raise InferenceError(f"Local prediction explanation failed: {exc}") from exc

    disclosures: list[str] = []
    if ctx.decision_threshold is not None or ctx.calibration_config is not None:
        disclosures.append(
            "Local feature contributions explain the underlying fitted estimator output space and "
            "do NOT directly decompose post-hoc probability calibration or decision threshold "
            "post-processing."
        )
    if explained_ctx.is_target_transformed:
        disclosures.append(
            f"Regression model uses target transform '{explained_ctx.target_transform_method}'; "
            "feature contributions reflect the estimator's transformed output space while the "
            "returned prediction is inverted back to original target units."
        )

    return {
        "model_version_id": ctx.model_version_id,
        "artifact_id": ctx.artifact_id,
        "artifact_checksum": ctx.artifact_checksum,
        "problem_type": ctx.problem_type,
        "background_source": bg_source,
        "decision_threshold": ctx.decision_threshold,
        "calibration_config": ctx.calibration_config,
        "target_transform_method": explained_ctx.target_transform_method,
        "feature_lineage": lineage.to_list(),
        "output_space_disclosures": disclosures,
        "explanation": explanation,
    }
