"""Step 15: Unit tests for deterministic, evidence-based explanation insights."""

from app.ml_engine.explainability.insights import generate_explanation_insights


def test_generate_explanation_insights_includes_evidence_and_avoids_causal_claims() -> None:
    insights = generate_explanation_insights(
        permutation_importance={
            "metric": "f1",
            "n_repeats": 5,
            "importances": [{"feature": "income", "importance_mean": 0.24, "importance_std": 0.03}],
        },
        linear_coefficients={
            "output_space": "log_odds",
            "coefficients": [
                {
                    "feature": "num__income",
                    "coefficient": 1.15,
                    "abs_coefficient": 1.15,
                    "direction": "positive",
                }
            ],
        },
        local_explanation={
            "method": "linear_contribution",
            "output_space": "log_odds",
            "contributions": [{"feature": "num__income", "contribution": 0.6}],
            "positive_contributions": [{"feature": "num__income", "contribution": 0.6}],
            "negative_contributions": [{"feature": "num__debt", "contribution": -0.3}],
        },
        ice={
            "feature": "income",
            "output_space": "probability",
            "sample_size": 3,
            "curves": [
                {"observation_index": 0, "values": [0.2, 0.5]},
                {"observation_index": 1, "values": [0.4, 0.9]},
            ],
        },
    )
    assert len(insights) == 5
    for ins in insights:
        assert ins["method"]
        assert ins["feature"]
        assert ins["output_space"]
        assert ins["measurement"]
        assert ins["limitation"]
        lower = ins["summary"].lower()
        assert "causes " not in lower
        assert "guaranteed fair" not in lower
