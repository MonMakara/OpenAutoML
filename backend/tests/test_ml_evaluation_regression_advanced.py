"""Step 14 tests: Advanced regression diagnostics (Q-Q, order, ranges, groups, errors)."""

import numpy as np
import pandas as pd

from app.ml_engine.evaluation.regression_advanced import compute_advanced_regression_diagnostics


def test_advanced_regression_diagnostics_complete_and_honest_caveats() -> None:
    rng = np.random.default_rng(23)
    n = 60
    yt = np.linspace(10.0, 100.0, n)
    # Deliberate heteroscedasticity: larger errors at higher target values
    noise = rng.normal(0.0, np.linspace(0.5, 8.0, n))
    yp = yt - noise
    yp[5] = yt[5] - 35.0  # Largest error at index 5

    feats = pd.DataFrame(
        {
            "region": np.where(np.arange(n) % 2 == 0, "north", "south"),
            "timestamp": np.arange(n)[::-1],
        }
    )

    res = compute_advanced_regression_diagnostics(
        row_indices=np.arange(n),
        y_true=yt,
        y_pred=yp,
        evaluation_source="held_out_test",
        feature_df=feats,
        time_column="timestamp",
        split_strategy="chronological",
        top_errors_limit=5,
    )
    assert res["available"] is True
    assert res["qq_plot"]["available"] is True
    assert "NOT a universal requirement" in res["qq_plot"]["caveat"]
    assert res["residuals_by_order"]["order_mode"] == "chronological (timestamp)"
    assert len(res["error_by_target_range"]) >= 2
    assert res["error_by_feature_group"]["available"] is True
    assert res["error_by_feature_group"]["feature"] == "region"
    assert res["largest_errors"][0]["row_index"] == 5
    assert any("Chronological" in lim for lim in res["limitations"])
    assert any("heteroscedasticity" in lim for lim in res["limitations"])
