"""Independent explainability report generation (JSON, CSV, HTML, Markdown)."""

import csv
import html
import io
import json
from typing import Any

from app.ml_engine.explainability.common import NON_CAUSAL_DISCLAIMER, XAI_SCHEMA_VERSION
from app.ml_engine.explainability.exceptions import ExplainabilityConfigError

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
SUPPORTED_REPORT_FORMATS = frozenset({"json", "csv", "html", "markdown"})


def neutralize_csv_cell(value: Any) -> str:
    """Prevent spreadsheet formula injection by prefixing dangerous leading characters."""
    text = "" if value is None else str(value)
    if text and text[0] in FORMULA_PREFIXES:
        return f"'{text}"
    return text


def generate_explainability_report(
    run_record: dict[str, Any],
    *,
    fmt: str = "json",
) -> tuple[str, str, str]:
    """Return `(content_str, media_type, file_extension)` for an explainability run."""
    normalized = fmt.strip().lower()
    if normalized not in SUPPORTED_REPORT_FORMATS:
        raise ExplainabilityConfigError(
            f"Unsupported report format '{fmt}'. Supported: {sorted(SUPPORTED_REPORT_FORMATS)}."
        )

    if normalized == "json":
        payload = {
            "report_schema_version": XAI_SCHEMA_VERSION,
            "run_id": run_record.get("run_id"),
            "artifact_id": run_record.get("artifact_id"),
            "artifact_source": run_record.get("artifact_source"),
            "model_id": run_record.get("model_id"),
            "model_display_name": run_record.get("model_display_name"),
            "problem_type": run_record.get("problem_type"),
            "dataset_id": run_record.get("dataset_id"),
            "experiment_id": run_record.get("experiment_id"),
            "split_id": run_record.get("split_id"),
            "data_selection": run_record.get("data_selection"),
            "feature_lineage": run_record.get("feature_lineage"),
            "sections": run_record.get("sections"),
            "insights": run_record.get("insights"),
            "warnings": run_record.get("warnings"),
            "non_causal_disclaimer": run_record.get("non_causal_disclaimer", NON_CAUSAL_DISCLAIMER),
            "created_at": run_record.get("created_at"),
        }
        return (
            json.dumps(payload, indent=2, allow_nan=False),
            "application/json",
            "json",
        )

    sections = run_record.get("sections") or {}

    if normalized == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "section",
                "feature",
                "value",
                "std_or_extra",
                "rank",
                "output_space",
                "model_id",
            ]
        )
        model_id = neutralize_csv_cell(run_record.get("model_id"))

        perm = sections.get("permutation_importance")
        if perm:
            out_space = f"metric_delta:{perm.get('metric')}"
            for item in perm.get("importances") or []:
                writer.writerow(
                    [
                        "permutation_importance",
                        neutralize_csv_cell(item.get("feature")),
                        neutralize_csv_cell(item.get("importance_mean")),
                        neutralize_csv_cell(item.get("importance_std")),
                        neutralize_csv_cell(item.get("rank")),
                        neutralize_csv_cell(out_space),
                        model_id,
                    ]
                )

        native = sections.get("native_importance")
        if native:
            out_space = str(native.get("importance_definition") or "model_native")
            for item in native.get("original_features") or []:
                writer.writerow(
                    [
                        "native_importance",
                        neutralize_csv_cell(item.get("feature")),
                        neutralize_csv_cell(item.get("normalized_importance")),
                        neutralize_csv_cell(item.get("importance")),
                        neutralize_csv_cell(item.get("rank")),
                        neutralize_csv_cell(out_space),
                        model_id,
                    ]
                )

        lin = sections.get("linear_coefficients")
        if lin:
            out_space = str(lin.get("output_space") or "")
            for item in lin.get("coefficients") or []:
                writer.writerow(
                    [
                        "linear_coefficients",
                        neutralize_csv_cell(item.get("feature")),
                        neutralize_csv_cell(item.get("coefficient")),
                        neutralize_csv_cell(item.get("direction")),
                        neutralize_csv_cell(item.get("rank")),
                        neutralize_csv_cell(out_space),
                        model_id,
                    ]
                )

        return buf.getvalue(), "text/csv; charset=utf-8", "csv"

    if normalized == "markdown":
        lines = [
            f"# Explainability Report — {run_record.get('model_display_name')}",
            "",
            f"- **Run ID:** `{run_record.get('run_id')}`",
            f"- **Artifact ID:** `{run_record.get('artifact_id')}`",
            f"- **Dataset ID:** `{run_record.get('dataset_id')}`",
            f"- **Problem Type:** `{run_record.get('problem_type')}`",
            f"- **Created At:** `{run_record.get('created_at')}`",
            "",
            f"> **Governance Notice:** {run_record.get('non_causal_disclaimer', NON_CAUSAL_DISCLAIMER)}",
            "",
            "## Key Insights",
        ]
        for ins in run_record.get("insights") or []:
            lines.append(
                f"- **[{ins.get('method')}]** {ins.get('summary')} "
                f"*(Output space: {ins.get('output_space')}; Limitation: {ins.get('limitation')})*"
            )
        return "\n".join(lines) + "\n", "text/markdown; charset=utf-8", "md"

    # Printable HTML with strict html.escape()
    esc = html.escape
    insight_items = "".join(
        f"<li><strong>[{esc(str(ins.get('method', '')))}]</strong> "
        f"{esc(str(ins.get('summary', '')))} "
        f"<small>(Output space: {esc(str(ins.get('output_space', '')))}; "
        f"Limitation: {esc(str(ins.get('limitation', '')))})</small></li>"
        for ins in (run_record.get("insights") or [])
    )
    html_doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Explainability Report - {esc(str(run_record.get('model_display_name', '')))}</title>"
        "</head><body>"
        f"<h1>Explainability Report: {esc(str(run_record.get('model_display_name', '')))}</h1>"
        f"<p><strong>Run ID:</strong> {esc(str(run_record.get('run_id', '')))} | "
        f"<strong>Artifact ID:</strong> {esc(str(run_record.get('artifact_id', '')))} | "
        f"<strong>Problem Type:</strong> {esc(str(run_record.get('problem_type', '')))}</p>"
        f"<blockquote>{esc(str(run_record.get('non_causal_disclaimer', NON_CAUSAL_DISCLAIMER)))}</blockquote>"
        f"<h2>Insights</h2><ul>{insight_items}</ul>"
        "</body></html>"
    )
    return html_doc, "text/html; charset=utf-8", "html"


def generate_combined_evaluation_explainability_report(
    evaluation_summary: dict[str, Any],
    xai_run_record: dict[str, Any],
    *,
    fmt: str = "json",
) -> tuple[str, str, str]:
    """Generate a combined report strictly separating evaluation evidence from XAI evidence."""
    normalized = fmt.strip().lower()
    if normalized not in {"json", "html", "markdown"}:
        raise ExplainabilityConfigError(
            f"Unsupported combined report format '{fmt}'. Supported: json, html, markdown."
        )

    combined_disclaimer = (
        "Model evaluation metrics measure predictive performance on the recorded evaluation "
        "partition; model explanations describe feature usage only and do not establish model "
        "accuracy, causality, or fairness."
    )

    if normalized == "json":
        payload = {
            "report_schema_version": XAI_SCHEMA_VERSION,
            "report_type": "combined_evaluation_and_explainability",
            "artifact_id": xai_run_record.get("artifact_id"),
            "evaluation_evidence": {
                "evaluation_id": evaluation_summary.get("id"),
                "evaluation_source": evaluation_summary.get("evaluation_source"),
                "primary_metric": evaluation_summary.get("primary_metric"),
                "primary_metric_value": evaluation_summary.get("primary_metric_value"),
                "metrics_summary": evaluation_summary.get("metrics_summary"),
                "threshold_config": evaluation_summary.get("threshold_config"),
                "calibration_config": evaluation_summary.get("calibration_config"),
            },
            "explanation_evidence": {
                "run_id": xai_run_record.get("run_id"),
                "requested_methods": xai_run_record.get("requested_methods"),
                "data_selection": xai_run_record.get("data_selection"),
                "evaluation_context": xai_run_record.get("evaluation_context"),
                "sections": xai_run_record.get("sections"),
                "insights": xai_run_record.get("insights"),
                "warnings": xai_run_record.get("warnings"),
            },
            "governance_disclaimer": combined_disclaimer,
        }
        return json.dumps(payload, indent=2, allow_nan=False), "application/json", "json"

    if normalized == "markdown":
        lines = [
            f"# Combined Evaluation & Explainability Report — {xai_run_record.get('model_display_name')}",
            "",
            f"> {combined_disclaimer}",
            "",
            "## 1. Model Evaluation Evidence",
            f"- **Evaluation ID:** `{evaluation_summary.get('id')}`",
            f"- **Evaluation Source:** `{evaluation_summary.get('evaluation_source')}`",
            f"- **Artifact ID:** `{xai_run_record.get('artifact_id')}`",
            f"- **Primary Metric ({evaluation_summary.get('primary_metric')}):** "
            f"`{evaluation_summary.get('primary_metric_value')}`",
            "",
            "## 2. Model Explanation Evidence",
            f"- **XAI Run ID:** `{xai_run_record.get('run_id')}`",
            f"- **Methods:** `{', '.join(xai_run_record.get('requested_methods') or [])}`",
            "",
            "### Insights",
        ]
        for ins in xai_run_record.get("insights") or []:
            lines.append(f"- **[{ins.get('method')}]** {ins.get('summary')}")
        return "\n".join(lines) + "\n", "text/markdown; charset=utf-8", "md"

    esc = html.escape
    insight_items = "".join(
        f"<li><strong>[{esc(str(ins.get('method', '')))}]</strong> "
        f"{esc(str(ins.get('summary', '')))}</li>"
        for ins in (xai_run_record.get("insights") or [])
    )
    html_doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Combined Evaluation &amp; Explainability Report</title></head><body>"
        f"<h1>Combined Report: {esc(str(xai_run_record.get('model_display_name', '')))}</h1>"
        f"<blockquote>{esc(combined_disclaimer)}</blockquote>"
        "<h2>1. Evaluation Evidence</h2>"
        f"<p>Evaluation ID: {esc(str(evaluation_summary.get('id', '')))} | "
        f"Source: {esc(str(evaluation_summary.get('evaluation_source', '')))} | "
        f"Primary Metric ({esc(str(evaluation_summary.get('primary_metric', '')))}): "
        f"{esc(str(evaluation_summary.get('primary_metric_value', '')))}</p>"
        "<h2>2. Explanation Evidence</h2>"
        f"<p>XAI Run ID: {esc(str(xai_run_record.get('run_id', '')))} | "
        f"Artifact ID: {esc(str(xai_run_record.get('artifact_id', '')))}</p>"
        f"<ul>{insight_items}</ul></body></html>"
    )
    return html_doc, "text/html; charset=utf-8", "html"
