"""Tests for downloadable CSV, JSON, and XLSX prediction result exports (Step 13)."""

from __future__ import annotations

import io
import json

from openpyxl import load_workbook

from app.inference.result_exporter import export_prediction_results


def _sample_payload() -> dict:
    return {
        "prediction_id": "12345678-aaaa-bbbb-cccc-1234567890ab",
        "model_version_id": "mv-1",
        "artifact_id": "art-1",
        "artifact_checksum": "a" * 64,
        "problem_type": "binary_classification",
        "target_column": "churn",
        "include_input_columns": True,
        "total_rows": 2,
        "successful_rows": 1,
        "failed_rows": 1,
        "rows": [
            {
                "row_index": 0,
                "status": "ok",
                "prediction": "=CMD|' /C calc'!A0",
                "probabilities": {"No": 0.2, "Yes": 0.8},
                "errors": [],
                "warnings": [{"code": "UNSEEN_CATEGORY", "message": "Unseen value"}],
                "inputs": {"customer": "+EVIL_INPUT", "age": 30},
            },
            {
                "row_index": 1,
                "status": "error",
                "prediction": None,
                "probabilities": None,
                "errors": [{"field": "age", "message": "Invalid number"}],
                "warnings": [],
                "inputs": {"customer": "Bob", "age": "bad"},
            },
        ],
    }


def test_prediction_result_exports_csv_json_xlsx_neutralize_formulas_and_respect_privacy() -> None:
    payload = _sample_payload()

    # 1. Default excludes input columns; CSV neutralizes formula-starting prediction
    csv_bytes, media, fname = export_prediction_results(
        payload, export_format="csv", include_input_columns=False
    )
    assert media.startswith("text/csv") and fname.endswith(".csv")
    csv_text = csv_bytes.decode("utf-8")
    assert "'=CMD|' /C calc'!A0" in csv_text
    assert "input_customer" not in csv_text

    # 2. Opt-in includes input columns and neutralizes formula in XLSX
    xlsx_bytes, media, fname = export_prediction_results(
        payload, export_format="xlsx", include_input_columns=True
    )
    assert fname.endswith(".xlsx")
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    ws = wb["Predictions"]
    headers = [cell.value for cell in ws[1]]
    row0 = [cell.value for cell in ws[2]]
    assert "input_customer" in headers
    assert row0[headers.index("prediction")] == "'=CMD|' /C calc'!A0"
    assert row0[headers.index("input_customer")] == "'+EVIL_INPUT"

    # 3. JSON export respects include_input_columns=False
    json_bytes, _, _ = export_prediction_results(
        payload, export_format="json", include_input_columns=False
    )
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert "inputs" not in parsed["rows"][0]
    assert [r["row_index"] for r in parsed["rows"]] == [0, 1]
