"""Step 28 tests: Multi-format evaluation report generation, CSV & HTML injection guards."""

import csv
import io
import json

from app.ml_engine.evaluation.reports import render_evaluation_report


def test_evaluation_reports_json_csv_html_markdown_and_injection_safety() -> None:
    ctx = {
        "evaluation_id": "eval-12345678",
        "evaluation_name": '=HYPERLINK("http://evil") <script>alert(1)</script>',
        "experiment_id": "exp-1",
        "experiment_name": "+CMD|calc",
        "dataset_id": "ds-1",
        "dataset_name": "Churn <img src=x onerror=alert(1)>",
        "dataset_checksum": "a" * 64,
        "split_id": "sp-1",
        "artifact_id": "art-1",
        "artifact_source": "training",
        "model_id": "logistic_regression",
        "display_name": "Logistic Regression",
        "problem_type": "binary_classification",
        "target_column": "churn",
        "positive_label": "yes",
        "selected_features": ["x1", "x2"],
        "evaluation_source": "held_out_test",
        "status": "completed",
        "n_observations": 25,
        "unique_observations": 25,
        "primary_metric": "f1",
        "primary_metric_value": 0.85,
        "metrics": {
            "f1": {
                "value": 0.85,
                "direction": "maximize",
                "available": True,
                "unavailable_reason": None,
            }
        },
        "hyperparameters": {"C": 1.0},
        "software_versions": {"scikit-learn": "1.10.0"},
        "warnings": ["Prior test evaluation warning"],
    }

    # 1. JSON report contains all 16 sections
    j_bytes, j_type, j_name = render_evaluation_report(ctx, report_format="json")
    assert j_type == "application/json" and j_name.endswith(".json")
    j_obj = json.loads(j_bytes.decode("utf-8"))
    for prefix in (
        "1_",
        "2_",
        "3_",
        "4_",
        "5_",
        "6_",
        "7_",
        "8_",
        "9_",
        "10_",
        "11_",
        "12_",
        "13_",
        "14_",
        "15_",
        "16_",
    ):
        assert any(k.startswith(prefix) for k in j_obj)

    # 2. CSV neutralizes formula injection
    c_bytes, c_type, c_name = render_evaluation_report(ctx, report_format="csv")
    assert "text/csv" in c_type and c_name.endswith(".csv")
    rows = list(csv.reader(io.StringIO(c_bytes.decode("utf-8"))))
    assert rows[1][1].startswith("'=")
    assert rows[1][2].startswith("'+")

    # 3. HTML escapes untrusted XSS payloads cleanly
    h_bytes, h_type, h_name = render_evaluation_report(ctx, report_format="html")
    assert "text/html" in h_type and h_name.endswith(".html")
    html_text = h_bytes.decode("utf-8")
    assert "<script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text

    # 4. Markdown
    m_bytes, m_type, m_name = render_evaluation_report(ctx, report_format="markdown")
    assert "text/markdown" in m_type and m_name.endswith(".md")
    assert "held_out_test" in m_bytes.decode("utf-8")
