"""Step 11 tests: Bounded classification error diagnostics & sensitive redaction (AML-090)."""

import numpy as np
import pandas as pd

from app.ml_engine.evaluation.classification_errors import compute_classification_error_analysis


def test_classification_error_analysis_fp_fn_confidence_order_and_redaction() -> None:
    rids = np.array([10, 11, 12, 13, 14])
    yt = np.array([0, 0, 1, 1, 1])
    yp = np.array(
        [0, 1, 1, 0, 0]
    )  # row 11=FP (conf 0.9), row 13=FN (conf 0.6), row 14=FN (conf 0.8)
    proba = np.array([[0.8, 0.2], [0.1, 0.9], [0.2, 0.8], [0.6, 0.4], [0.8, 0.2]])
    feats = pd.DataFrame(
        {
            "age": [25, 42, 31, 55, 60],
            "user_email": ["a@x.com", "b@x.com", "c@x.com", "d@x.com", "e@x.com"],
        }
    )

    res = compute_classification_error_analysis(
        rids,
        yt,
        yp,
        classes=["no", "yes"],
        positive_index=1,
        y_proba=proba,
        feature_df=feats,
        evaluation_source="validation_partition",
        max_examples=2,
    )
    assert res["available"] is True
    assert res["correct_count"] == 2
    assert res["incorrect_count"] == 3
    assert res["false_positives_count"] == 1
    assert res["false_negatives_count"] == 2
    assert res["examples_truncated"] is True
    assert len(res["examples"]) == 2
    # Most confident errors appear first: row 11 (0.9) then row 14 (0.8)
    assert [e["row_index"] for e in res["examples"]] == [11, 14]
    assert res["examples"][0]["error_type"] == "false_positive"
    assert res["examples"][1]["error_type"] == "false_negative"
    # Sensitive column redacted
    assert res["examples"][0]["features"]["user_email"] == "[redacted]"
    assert res["examples"][0]["features"]["age"] == 42
    assert "do not establish causation" in res["disclaimer"]
