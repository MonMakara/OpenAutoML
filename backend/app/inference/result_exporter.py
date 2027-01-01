"""Downloadable CSV, JSON, and XLSX prediction result exports with formula-injection guards (Step 13)."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from openpyxl import Workbook

from app.inference.exceptions import BatchPredictionError

VALID_RESULT_EXPORT_FORMATS = frozenset({"csv", "json", "xlsx"})
MAX_RESULT_EXPORT_BYTES = 20 * 1024 * 1024  # 20 MiB cap
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def neutralize_spreadsheet_cell(value: Any) -> Any:
    """Prevent CSV/XLSX spreadsheet formula injection while preserving numbers & nulls."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return f"'{text}"
    return text


def _build_flat_rows(
    payload: dict[str, Any], *, include_input_columns: bool
) -> tuple[list[str], list[dict[str, Any]]]:
    rows = payload.get("rows") or []
    prob_keys: list[str] = []
    input_keys: list[str] = []

    for r in rows:
        probs = r.get("probabilities")
        if isinstance(probs, dict):
            for k in probs:
                if str(k) not in prob_keys:
                    prob_keys.append(str(k))
        if include_input_columns and isinstance(r.get("inputs"), dict):
            for k in r["inputs"]:
                if str(k) not in input_keys:
                    input_keys.append(str(k))

    headers = ["row_index", "status", "prediction"]
    headers.extend(f"proba_{k}" for k in prob_keys)
    headers.extend(["errors", "warnings"])
    if include_input_columns:
        headers.extend(f"input_{k}" for k in input_keys)

    flat: list[dict[str, Any]] = []
    for r in rows:
        out: dict[str, Any] = {
            "row_index": r.get("row_index"),
            "status": r.get("status"),
            "prediction": r.get("prediction"),
        }
        probs = r.get("probabilities") if isinstance(r.get("probabilities"), dict) else {}
        for k in prob_keys:
            out[f"proba_{k}"] = probs.get(k)
        errs = r.get("errors") or []
        warns = r.get("warnings") or []
        out["errors"] = "; ".join(
            f"{e.get('field', '')}: {e.get('message', '')}" for e in errs if isinstance(e, dict)
        )
        out["warnings"] = "; ".join(
            f"{w.get('code', '')}: {w.get('message', '')}" for w in warns if isinstance(w, dict)
        )
        if include_input_columns:
            inp = r.get("inputs") if isinstance(r.get("inputs"), dict) else {}
            for k in input_keys:
                out[f"input_{k}"] = inp.get(k)
        flat.append(out)
    return headers, flat


def export_prediction_results(
    payload: dict[str, Any],
    *,
    export_format: str = "csv",
    include_input_columns: bool = False,
) -> tuple[bytes, str, str]:
    """Serialize batch prediction results into CSV, JSON, or XLSX with safe headers & bounds.

    Returns `(content_bytes, media_type, safe_download_filename)`.
    """
    fmt = export_format.strip().lower()
    if fmt not in VALID_RESULT_EXPORT_FORMATS:
        raise BatchPredictionError(
            f"Unsupported prediction export format '{export_format}'. "
            f"Supported: {sorted(VALID_RESULT_EXPORT_FORMATS)}."
        )

    pred_id = str(payload.get("prediction_id") or "batch")[:8]
    allow_inputs = bool(include_input_columns and payload.get("include_input_columns"))

    if fmt == "json":
        cleaned_rows: list[dict[str, Any]] = []
        for r in payload.get("rows") or []:
            row_copy = {k: v for k, v in r.items() if k != "inputs" or allow_inputs}
            cleaned_rows.append(row_copy)
        out_doc = {
            "prediction_id": payload.get("prediction_id"),
            "model_version_id": payload.get("model_version_id"),
            "artifact_id": payload.get("artifact_id"),
            "artifact_checksum": payload.get("artifact_checksum"),
            "problem_type": payload.get("problem_type"),
            "target_column": payload.get("target_column"),
            "total_rows": payload.get("total_rows", len(cleaned_rows)),
            "successful_rows": payload.get("successful_rows", 0),
            "failed_rows": payload.get("failed_rows", 0),
            "include_input_columns": allow_inputs,
            "rows": cleaned_rows,
        }
        data = json.dumps(out_doc, indent=2, allow_nan=False).encode("utf-8")
        media = "application/json; charset=utf-8"
        filename = f"predictions-{pred_id}.json"

    elif fmt == "csv":
        headers, flat = _build_flat_rows(payload, include_input_columns=allow_inputs)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in flat:
            writer.writerow({k: neutralize_spreadsheet_cell(v) for k, v in row.items()})
        data = buf.getvalue().encode("utf-8")
        media = "text/csv; charset=utf-8"
        filename = f"predictions-{pred_id}.csv"

    else:  # xlsx
        headers, flat = _build_flat_rows(payload, include_input_columns=allow_inputs)
        wb = Workbook()
        ws = wb.active
        ws.title = "Predictions"
        ws.append([neutralize_spreadsheet_cell(h) for h in headers])
        for row in flat:
            ws.append([neutralize_spreadsheet_cell(row.get(h)) for h in headers])
        out_buf = io.BytesIO()
        wb.save(out_buf)
        data = out_buf.getvalue()
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        filename = f"predictions-{pred_id}.xlsx"

    if len(data) > MAX_RESULT_EXPORT_BYTES:
        raise BatchPredictionError(
            f"Exported prediction file ({len(data):,} bytes) exceeds limit "
            f"({MAX_RESULT_EXPORT_BYTES:,} bytes)."
        )
    return data, media, filename
