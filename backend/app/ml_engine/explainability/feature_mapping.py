"""Feature lineage and original-to-transformed explanation mapping."""

from dataclasses import asdict, dataclass
from typing import Any

from app.ml_engine.explainability.artifact_context import ExplainedArtifactContext


@dataclass(frozen=True)
class FeatureLineageEntry:
    """Lineage metadata linking one final model input feature back to original columns."""

    output_feature: str
    post_user_feature: str
    source_columns: tuple[str, ...]
    transformation_chain: tuple[str, ...]
    is_engineered: bool
    is_multi_source: bool
    aggregatable_to_original: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_columns"] = list(self.source_columns)
        data["transformation_chain"] = list(self.transformation_chain)
        return data


@dataclass(frozen=True)
class FeatureLineageMap:
    """Complete lineage mapping for a fitted OpenAutoML pipeline."""

    input_features: tuple[str, ...]
    output_features: tuple[str, ...]
    entries: tuple[FeatureLineageEntry, ...]

    def by_output_feature(self) -> dict[str, FeatureLineageEntry]:
        return {entry.output_feature: entry for entry in self.entries}

    def to_list(self) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.entries]


def _extract_adapter_base_name(
    output_feature: str, post_user_set: set[str]
) -> tuple[str, list[str]]:
    """Strip `num__` / `cat__` ColumnTransformer prefixes and OHE category suffixes."""
    if output_feature.startswith("num__"):
        raw = output_feature[len("num__") :]
        return raw, ["model_adapter_numeric"]
    if output_feature.startswith("cat__"):
        raw = output_feature[len("cat__") :]
        # Match longest known post_user_feature prefix followed by `_`
        for cand in sorted(post_user_set, key=len, reverse=True):
            if raw == cand or raw.startswith(f"{cand}_"):
                return cand, ["model_adapter_one_hot"]
        return raw, ["model_adapter_one_hot"]
    return output_feature, []


def _trace_user_preprocessor(
    post_feat: str,
    input_set: set[str],
    ctx: ExplainedArtifactContext,
) -> tuple[tuple[str, ...], list[str], bool]:
    """Trace a post-M4 feature name back to original input columns and M4 steps."""
    prep_cfg = getattr(ctx.fitted_pipeline, "preprocessing_config", None)
    if prep_cfg is None or not getattr(prep_cfg, "steps", None):
        if post_feat in input_set:
            return (post_feat,), [], False
        # Fallback prefix check for OHE
        for col in sorted(input_set, key=len, reverse=True):
            if post_feat.startswith(f"{col}_"):
                return (col,), ["encoding"], False
        return (post_feat,), [], False

    # Inspect enabled M4 steps in order
    chain: list[str] = []
    # Check feature engineering steps first for multi-column engineered outputs
    for step in prep_cfg.steps:
        if not step.enabled:
            continue
        if step.category == "feature_engineering":
            cols = list(str(c) for c in (step.columns or []) if str(c) in input_set)
            for pair in step.params.get("pairs", []) or []:
                if isinstance(pair, dict):
                    for key_name in ("left", "right", "numerator", "denominator"):
                        col_name = pair.get(key_name)
                        if col_name and str(col_name) in input_set and str(col_name) not in cols:
                            cols.append(str(col_name))
                elif isinstance(pair, (list, tuple)):
                    for col_name in pair:
                        if str(col_name) in input_set and str(col_name) not in cols:
                            cols.append(str(col_name))
            op = step.operation
            # Engineered columns typically include the operation or column names
            if post_feat not in input_set and any(
                post_feat.startswith(f"{c}_") or f"_{c}" in post_feat or op in post_feat
                for c in cols
            ):
                chain.append(f"feature_engineering:{op}")
                return tuple(cols) if cols else (post_feat,), chain, True

    # Check single-column encoding / scaling / transformations
    matched_col: str | None = None
    if post_feat in input_set:
        matched_col = post_feat
    else:
        for col in sorted(input_set, key=len, reverse=True):
            if post_feat.startswith(f"{col}_"):
                matched_col = col
                break

    if matched_col is None:
        return (post_feat,), chain, False

    for step in prep_cfg.steps:
        if not step.enabled:
            continue
        step_cols = set(str(c) for c in (step.columns or []))
        if not step_cols or matched_col in step_cols:
            if step.category in {
                "encoding",
                "scaling",
                "transformations",
                "outliers",
                "missing_values",
            }:
                chain.append(f"{step.category}:{step.operation}")

    return (matched_col,), chain, False


def build_feature_lineage(ctx: ExplainedArtifactContext) -> FeatureLineageMap:
    """Build an explicit lineage map between original inputs and final estimator features."""
    input_set = set(ctx.input_features)
    post_user_set = set(ctx.post_user_features)
    entries: list[FeatureLineageEntry] = []

    for out_feat in ctx.output_features:
        post_feat, adapter_chain = _extract_adapter_base_name(out_feat, post_user_set)
        sources, prep_chain, is_eng = _trace_user_preprocessor(post_feat, input_set, ctx)
        is_multi = len(sources) > 1
        entries.append(
            FeatureLineageEntry(
                output_feature=out_feat,
                post_user_feature=post_feat,
                source_columns=sources,
                transformation_chain=tuple(prep_chain + adapter_chain),
                is_engineered=is_eng,
                is_multi_source=is_multi,
                aggregatable_to_original=not is_multi,
            )
        )

    return FeatureLineageMap(
        input_features=ctx.input_features,
        output_features=ctx.output_features,
        entries=tuple(entries),
    )


def aggregate_additive_contributions(
    lineage: FeatureLineageMap,
    transformed_values: dict[str, float],
    *,
    absolute: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Aggregate additive transformed-feature values to original columns when unambiguous.

    Multi-source engineered features (e.g. interactions/ratios) are preserved as distinct
    entries rather than misattributed to a single original column.
    """
    grouped: dict[str, dict[str, Any]] = {}
    for entry in lineage.entries:
        if entry.output_feature not in transformed_values:
            continue
        val = float(transformed_values[entry.output_feature])
        contrib = abs(val) if absolute else val
        if entry.aggregatable_to_original and len(entry.source_columns) == 1:
            key = entry.source_columns[0]
            label = key
            sources = [key]
            is_multi = False
        else:
            key = f"engineered::{entry.output_feature}"
            label = entry.post_user_feature
            sources = list(entry.source_columns)
            is_multi = True

        if key not in grouped:
            grouped[key] = {
                "feature": label,
                "source_columns": sources,
                "is_multi_source": is_multi,
                "value": 0.0,
                "component_features": [],
            }
        grouped[key]["value"] += contrib
        grouped[key]["component_features"].append(entry.output_feature)

    items = sorted(grouped.values(), key=lambda x: abs(x["value"]), reverse=True)
    method = (
        "sum_of_abs_additive_components_preserving_multi_source"
        if absolute
        else "sum_of_signed_additive_components_preserving_multi_source"
    )
    return items, method
