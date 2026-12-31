"""Step 19: Unit tests for explainability report generation & injection protections."""

import json

import pytest

from app.ml_engine.explainability.exceptions import ExplainabilityConfigError
from app.ml_engine.explainability.reports import generate_explainability_report


def test_explainability_reports_json_csv_html_markdown_and_injection_guards() -> None:
    record = {
        "run_id": "run-123",
        "artifact_id": "art-456",
        "artifact_source": "training",
        "model_id": "logistic_regression",
        "model_display_name": "<script>alert(1)</script>Model",
        "problem_type": "binary_classification",
        "dataset_id": "ds-1",
        "experiment_id": "exp-1",
        "split_id": "split-1",
        "data_selection": {"background": {"partition": "train", "sample_size": 20}},
        "feature_lineage": [],
        "sections": {
            "permutation_importance": {
                "metric": "f1",
                "importances": [
                    {
                        "feature": "=CMD|' /C calc'!A0",
                        "importance_mean": 0.35,
                        "importance_std": 0.02,
                        "rank": 1,
                    }
                ],
            }
        },
        "insights": [
            {
                "method": "permutation_importance",
                "summary": "<b>feature</b> ranked #1",
                "output_space": "metric_delta:f1",
                "limitation": "Non-causal.",
            }
        ],
        "warnings": [],
        "created_at": "2026-12-31T00:00:00+00:00",
    }

    j_txt, j_mime, j_ext = generate_explainability_report(record, fmt="json")
    assert j_mime == "application/json" and j_ext == "json"
    assert json.loads(j_txt)["run_id"] == "run-123"

    c_txt, c_mime, c_ext = generate_explainability_report(record, fmt="csv")
    assert "text/csv" in c_mime and c_ext == "csv"
    assert "'=CMD|' /C calc'!A0" in c_txt

    h_txt, h_mime, h_ext = generate_explainability_report(record, fmt="html")
    assert "text/html" in h_mime and h_ext == "html"
    assert "<script>" not in h_txt
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in h_txt

    m_txt, m_mime, m_ext = generate_explainability_report(record, fmt="markdown")
    assert "text/markdown" in m_mime and m_ext == "md"
    assert "# Explainability Report" in m_txt

    with pytest.raises(ExplainabilityConfigError, match="Unsupported report format"):
        generate_explainability_report(record, fmt="exe")
