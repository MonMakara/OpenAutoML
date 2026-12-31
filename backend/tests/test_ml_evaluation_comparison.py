"""Step 18 tests: Unified compatible model comparison & incompatibility separation (AML-090)."""

from app.ml_engine.evaluation.comparison import ComparableModelEntry, compare_model_entries


def _entry(**overrides: object) -> ComparableModelEntry:
    base = {
        "entry_id": "e1",
        "source_kind": "training",
        "run_id": "r1",
        "run_name": "Run 1",
        "model_id": "logistic_regression",
        "display_name": "Logistic Regression",
        "label": "LR Default",
        "dataset_id": "ds-1",
        "dataset_checksum": "sha-1",
        "target_column": "y",
        "problem_type": "binary_classification",
        "evaluation_source": "cross_validation",
        "split_id": "sp-1",
        "cv_strategy": "stratified_kfold",
        "cv_n_splits": 5,
        "averaging": "binary",
        "positive_label": "1",
        "n_observations": 200,
        "primary_metric": "f1",
        "metrics": {"f1": 0.82},
        "metric_stds": {"f1": 0.03},
        "training_duration_seconds": 0.5,
    }
    base.update(overrides)
    return ComparableModelEntry(**base)


def test_comparison_ranks_compatible_training_and_optimization_and_separates_incompatible() -> None:
    entries = [
        _entry(
            entry_id="tr-lr", source_kind="training", metrics={"f1": 0.82}, metric_stds={"f1": 0.03}
        ),
        _entry(
            entry_id="opt-rf",
            source_kind="optimization",
            model_id="random_forest_classifier",
            display_name="Random Forest",
            metrics={"f1": 0.88},
            metric_stds={"f1": 0.02},
        ),
        _entry(entry_id="base", is_baseline=True, metrics={"f1": 0.50}),
        _entry(
            entry_id="failed", status="failed", eligible_for_ranking=False, metrics={"f1": 0.99}
        ),
        # Different split_id -> MUST be placed in a separate group!
        _entry(entry_id="diff-split", split_id="sp-2", metrics={"f1": 0.95}),
        # Held-out test -> MUST stay outside development selection leaderboard!
        _entry(entry_id="final-test", evaluation_source="held_out_test", metrics={"f1": 0.86}),
    ]

    res = compare_model_entries(entries, rank_by_metric="f1")
    assert res["compatible_single_group"] is False
    assert res["group_count"] == 2
    assert len(res["held_out_reports"]) == 1
    assert res["held_out_reports"][0]["entry_id"] == "final-test"

    sp1_group = next(
        g for g in res["comparison_groups"] if g["comparability_context"]["split_id"] == "sp-1"
    )
    ranked = sp1_group["ranked_candidates"]
    assert [r["entry_id"] for r in ranked] == ["opt-rf", "tr-lr"]
    assert [r["rank"] for r in ranked] == [1, 2]
    assert len(sp1_group["baselines"]) == 1
    assert len(sp1_group["excluded_candidates"]) == 1
    assert sp1_group["excluded_candidates"][0]["entry_id"] == "failed"
