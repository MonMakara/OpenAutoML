"""Multi-format downloadable evaluation report generator (JSON, CSV, HTML, Markdown — Step 28)."""

import csv
import html
import io
import json
import re
from typing import Any

from app.ml_engine.evaluation.common import (
    DIAGNOSTIC_NON_CAUSAL_NOTE,
    HELD_OUT_GOVERNANCE_NOTE,
    MAX_REPORT_BYTES,
)
from app.ml_engine.evaluation.exceptions import EvaluationCompatibilityError

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def neutralize_csv_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return f"'{text}"
    return text


def _safe_filename(evaluation_id: str, ext: str) -> str:
    slug = _SAFE_SLUG_RE.sub("", str(evaluation_id))[:12] or "report"
    return f"evaluation_{slug}.{ext}"


def _build_structured_report(ctx: dict[str, Any]) -> dict[str, Any]:
    """Assemble the canonical 16-section report payload with zero raw dataset rows."""
    return {
        "report_schema_version": "1.0",
        "1_experiment_overview": {
            "evaluation_id": ctx.get("evaluation_id"),
            "evaluation_name": ctx.get("evaluation_name"),
            "experiment_id": ctx.get("experiment_id"),
            "experiment_name": ctx.get("experiment_name"),
            "evaluation_source": ctx.get("evaluation_source"),
            "status": ctx.get("status"),
            "evaluated_at": ctx.get("evaluated_at"),
        },
        "2_dataset_information": {
            "dataset_id": ctx.get("dataset_id"),
            "dataset_name": ctx.get("dataset_name"),
            "dataset_checksum": ctx.get("dataset_checksum"),
            "evaluated_observations": ctx.get("n_observations"),
            "unique_observations": ctx.get("unique_observations"),
        },
        "3_problem_type": ctx.get("problem_type"),
        "4_target_definition": {
            "target_column": ctx.get("target_column"),
            "positive_label": ctx.get("positive_label"),
        },
        "5_selected_features": list(ctx.get("selected_features") or []),
        "6_preprocessing_configuration": ctx.get("preprocessing_summary") or {},
        "7_model_algorithm": {
            "model_id": ctx.get("model_id"),
            "display_name": ctx.get("display_name"),
            "artifact_id": ctx.get("artifact_id"),
            "artifact_source": ctx.get("artifact_source"),
        },
        "8_hyperparameters": ctx.get("hyperparameters") or {},
        "9_validation_protocol": ctx.get("validation_protocol") or {},
        "10_development_cross_validation_results": ctx.get("development_results") or {},
        "11_baseline_comparison": ctx.get("baseline_comparison"),
        "12_final_held_out_results": (
            {
                "evaluation_source": "held_out_test",
                "primary_metric": ctx.get("primary_metric"),
                "primary_metric_value": ctx.get("primary_metric_value"),
                "metrics": ctx.get("metrics") or {},
                "test_reuse_summary": ctx.get("test_reuse_summary"),
            }
            if ctx.get("evaluation_source") == "held_out_test"
            else None
        ),
        "13_diagnostic_summaries": ctx.get("diagnostic_summaries") or {},
        "14_model_limitations": [
            DIAGNOSTIC_NON_CAUSAL_NOTE,
            HELD_OUT_GOVERNANCE_NOTE,
            *(ctx.get("limitations") or []),
        ],
        "15_evaluation_warnings": list(ctx.get("warnings") or []),
        "16_reproducibility_metadata": {
            "experiment_snapshot_id": ctx.get("snapshot_id"),
            "split_id": ctx.get("split_id"),
            "dataset_checksum": ctx.get("dataset_checksum"),
            "artifact_id": ctx.get("artifact_id"),
            "threshold_config": ctx.get("threshold_config"),
            "calibration_config": ctx.get("calibration_config"),
            "software_versions": ctx.get("software_versions") or {},
        },
        "metrics_on_evaluated_source": {
            "evaluation_source": ctx.get("evaluation_source"),
            "primary_metric": ctx.get("primary_metric"),
            "primary_metric_value": ctx.get("primary_metric_value"),
            "metrics": ctx.get("metrics") or {},
        },
        "insights": list(ctx.get("insights") or []),
    }


def _render_csv(report: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "evaluation_id",
            "evaluation_name",
            "experiment_name",
            "problem_type",
            "model_id",
            "evaluation_source",
            "metric_id",
            "value",
            "direction",
            "available",
            "unavailable_reason",
        ]
    )
    ov = report["1_experiment_overview"]
    algo = report["7_model_algorithm"]
    metrics_block = report["metrics_on_evaluated_source"].get("metrics") or {}
    if not metrics_block:
        writer.writerow(
            [
                neutralize_csv_cell(ov.get("evaluation_id")),
                neutralize_csv_cell(ov.get("evaluation_name")),
                neutralize_csv_cell(ov.get("experiment_name")),
                neutralize_csv_cell(report.get("3_problem_type")),
                neutralize_csv_cell(algo.get("model_id")),
                neutralize_csv_cell(ov.get("evaluation_source")),
                neutralize_csv_cell(report["metrics_on_evaluated_source"].get("primary_metric")),
                neutralize_csv_cell(
                    report["metrics_on_evaluated_source"].get("primary_metric_value")
                ),
                "",
                "true",
                "",
            ]
        )
    else:
        for mid, detail in metrics_block.items():
            if isinstance(detail, dict):
                val = detail.get("value")
                direction = detail.get("direction", "")
                avail = detail.get("available", val is not None)
                reason = detail.get("unavailable_reason", "")
            else:
                val, direction, avail, reason = detail, "", val is not None, ""
            writer.writerow(
                [
                    neutralize_csv_cell(ov.get("evaluation_id")),
                    neutralize_csv_cell(ov.get("evaluation_name")),
                    neutralize_csv_cell(ov.get("experiment_name")),
                    neutralize_csv_cell(report.get("3_problem_type")),
                    neutralize_csv_cell(algo.get("model_id")),
                    neutralize_csv_cell(ov.get("evaluation_source")),
                    neutralize_csv_cell(mid),
                    neutralize_csv_cell(val),
                    neutralize_csv_cell(direction),
                    neutralize_csv_cell(avail),
                    neutralize_csv_cell(reason),
                ]
            )
    return buf.getvalue().encode("utf-8")


def _render_markdown(report: dict[str, Any]) -> bytes:
    ov = report["1_experiment_overview"]
    ds = report["2_dataset_information"]
    algo = report["7_model_algorithm"]
    repro = report["16_reproducibility_metadata"]
    lines = [
        f"# OpenAutoML Evaluation Report — {ov.get('evaluation_name')}",
        "",
        f"- **Evaluation Source:** `{ov.get('evaluation_source')}`",
        f"- **Experiment:** {ov.get('experiment_name')} (`{ov.get('experiment_id')}`)",
        f"- **Dataset:** {ds.get('dataset_name')} (`{ds.get('dataset_id')}`, rows evaluated: {ds.get('evaluated_observations')})",
        f"- **Problem Type:** `{report.get('3_problem_type')}`",
        f"- **Target Column:** `{report['4_target_definition'].get('target_column')}`",
        f"- **Algorithm:** {algo.get('display_name')} (`{algo.get('model_id')}`)",
        f"- **Evaluated At:** {ov.get('evaluated_at')}",
        "",
        f"## Metrics (`{ov.get('evaluation_source')}`)",
        "",
        "| Metric | Value | Direction | Available | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mid, detail in (report["metrics_on_evaluated_source"].get("metrics") or {}).items():
        if isinstance(detail, dict):
            lines.append(
                f"| `{mid}` | `{detail.get('value')}` | `{detail.get('direction', '')}` | "
                f"{detail.get('available')} | {detail.get('unavailable_reason') or ''} |"
            )
    lines.extend(
        [
            "",
            "## Reproducibility Metadata",
            f"- **Dataset SHA-256:** `{repro.get('dataset_checksum')}`",
            f"- **Split ID:** `{repro.get('split_id')}`",
            f"- **Artifact ID:** `{repro.get('artifact_id')}`",
            f"- **Software Versions:** `{json.dumps(repro.get('software_versions') or {})}`",
            "",
            "## Warnings & Limitations",
        ]
    )
    for w in report.get("15_evaluation_warnings") or []:
        lines.append(f"- Warning: {w}")
    for lim in report.get("14_model_limitations") or []:
        lines.append(f"- Limitation: {lim}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _render_html(report: dict[str, Any]) -> bytes:
    esc = lambda v: html.escape("" if v is None else str(v), quote=True)  # noqa: E731
    ov = report["1_experiment_overview"]
    ds = report["2_dataset_information"]
    algo = report["7_model_algorithm"]
    repro = report["16_reproducibility_metadata"]

    metric_rows = []
    for mid, detail in (report["metrics_on_evaluated_source"].get("metrics") or {}).items():
        if isinstance(detail, dict):
            metric_rows.append(
                "<tr>"
                f"<td><code>{esc(mid)}</code></td>"
                f"<td><strong>{esc(detail.get('value'))}</strong></td>"
                f"<td>{esc(detail.get('direction'))}</td>"
                f"<td>{esc(detail.get('available'))}</td>"
                f"<td>{esc(detail.get('unavailable_reason') or '')}</td>"
                "</tr>"
            )
    warning_items = "".join(
        f"<li>{esc(w)}</li>" for w in (report.get("15_evaluation_warnings") or [])
    )
    limitation_items = "".join(
        f"<li>{esc(lim)}</li>" for lim in (report.get("14_model_limitations") or [])
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>OpenAutoML Evaluation Report — {esc(ov.get("evaluation_name"))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; color: #0f172a; margin: 2rem auto; max-width: 920px; line-height: 1.5; }}
  h1, h2 {{ color: #1e293b; }}
  .badge {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 6px; background: #e2e8f0; font-weight: 600; font-size: 0.85rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 0.45rem 0.65rem; text-align: left; font-size: 0.9rem; }}
  th {{ background: #f8fafc; }}
  pre {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 0.75rem; border-radius: 6px; overflow-x: auto; font-size: 0.82rem; }}
</style>
</head>
<body>
  <h1>OpenAutoML Model Evaluation Report</h1>
  <p><span class="badge">Source: {esc(ov.get("evaluation_source"))}</span>
     <span class="badge">Problem: {esc(report.get("3_problem_type"))}</span>
     <span class="badge">Status: {esc(ov.get("status"))}</span></p>
  <h2>1. Overview &amp; Model</h2>
  <ul>
    <li><strong>Evaluation:</strong> {esc(ov.get("evaluation_name"))} (<code>{esc(ov.get("evaluation_id"))}</code>)</li>
    <li><strong>Experiment:</strong> {esc(ov.get("experiment_name"))} (<code>{esc(ov.get("experiment_id"))}</code>)</li>
    <li><strong>Dataset:</strong> {esc(ds.get("dataset_name"))} — {esc(ds.get("evaluated_observations"))} evaluated observations</li>
    <li><strong>Target:</strong> <code>{esc(report["4_target_definition"].get("target_column"))}</code></li>
    <li><strong>Algorithm:</strong> {esc(algo.get("display_name"))} (<code>{esc(algo.get("model_id"))}</code>)</li>
    <li><strong>Evaluated At:</strong> {esc(ov.get("evaluated_at"))}</li>
  </ul>
  <h2>2. Metrics ({esc(ov.get("evaluation_source"))})</h2>
  <table>
    <thead><tr><th>Metric</th><th>Value</th><th>Direction</th><th>Available</th><th>Notes</th></tr></thead>
    <tbody>{"".join(metric_rows)}</tbody>
  </table>
  <h2>3. Hyperparameters &amp; Reproducibility</h2>
  <pre>{esc(json.dumps({"hyperparameters": report["8_hyperparameters"], "reproducibility": repro}, indent=2))}</pre>
  <h2>4. Warnings</h2>
  <ul>{warning_items or "<li>None</li>"}</ul>
  <h2>5. Limitations &amp; Governance</h2>
  <ul>{limitation_items}</ul>
</body>
</html>
"""
    return doc.encode("utf-8")


def render_evaluation_report(
    report_context: dict[str, Any],
    *,
    report_format: str = "json",
) -> tuple[bytes, str, str]:
    """Render a safe, bounded evaluation report in JSON, CSV, HTML, or Markdown."""
    fmt = report_format.strip().lower()
    if fmt == "md":
        fmt = "markdown"
    if fmt not in {"json", "csv", "html", "markdown"}:
        raise EvaluationCompatibilityError(
            "Unsupported report format. Use 'json', 'csv', 'html', or 'markdown'."
        )

    structured = _build_structured_report(report_context)
    eval_id = str(report_context.get("evaluation_id") or "report")

    if fmt == "json":
        content = json.dumps(structured, indent=2, allow_nan=False).encode("utf-8")
        media, ext = "application/json", "json"
    elif fmt == "csv":
        content = _render_csv(structured)
        media, ext = "text/csv; charset=utf-8", "csv"
    elif fmt == "html":
        content = _render_html(structured)
        media, ext = "text/html; charset=utf-8", "html"
    else:
        content = _render_markdown(structured)
        media, ext = "text/markdown; charset=utf-8", "md"

    if len(content) > MAX_REPORT_BYTES:
        raise EvaluationCompatibilityError(
            f"Generated report exceeds maximum permitted size ({MAX_REPORT_BYTES} bytes)."
        )
    return content, media, _safe_filename(eval_id, ext)
