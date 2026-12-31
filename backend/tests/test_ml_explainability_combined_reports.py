"""Step 26: Unit and API tests for combined evaluation + explainability reports."""

import json

import pytest

from app.ml_engine.explainability.exceptions import ExplainabilityConfigError
from app.ml_engine.explainability.reports import generate_combined_evaluation_explainability_report


def test_combined_evaluation_and_explainability_report_formats_and_escaping() -> None:
    ev = {
        "id": "eval-1",
        "evaluation_source": "validation_partition",
        "primary_metric": "f1",
        "primary_metric_value": 0.91,
        "metrics_summary": {"f1": 0.91},
        "threshold_config": {"decision_threshold": 0.5},
        "calibration_config": {"calibration_method": "none"},
    }
    xai = {
        "run_id": "xai-1",
        "artifact_id": "art-1",
        "model_display_name": "<img src=x onerror=alert(1)>LR",
        "requested_methods": ["linear_coefficients"],
        "data_selection": {"background": {"partition": "train", "sample_size": 20}},
        "evaluation_context": {"evaluation_id": "eval-1"},
        "sections": {},
        "insights": [{"method": "linear_coefficients", "summary": "f1 positive"}],
        "warnings": [],
    }

    j_txt, _, j_ext = generate_combined_evaluation_explainability_report(ev, xai, fmt="json")
    assert j_ext == "json"
    parsed = json.loads(j_txt)
    assert parsed["evaluation_evidence"]["evaluation_id"] == "eval-1"
    assert parsed["explanation_evidence"]["run_id"] == "xai-1"

    h_txt, _, h_ext = generate_combined_evaluation_explainability_report(ev, xai, fmt="html")
    assert h_ext == "html"
    assert "<img" not in h_txt
    assert "&lt;img" in h_txt

    m_txt, _, m_ext = generate_combined_evaluation_explainability_report(ev, xai, fmt="markdown")
    assert m_ext == "md"
    assert "## 1. Model Evaluation Evidence" in m_txt
    assert "## 2. Model Explanation Evidence" in m_txt

    with pytest.raises(ExplainabilityConfigError):
        generate_combined_evaluation_explainability_report(ev, xai, fmt="csv")
