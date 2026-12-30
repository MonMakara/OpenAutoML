"""Tests for leakage-safe One-Hot and Ordinal categorical encoding."""

import pandas as pd

from app.ml_engine.preprocessing.encoding import CategoricalEncoderTransformer


def test_one_hot_encoding_handles_unseen_and_missing_categories_deterministically() -> None:
    train_df = pd.DataFrame({"city": ["Austin", "Denver", "Austin", None], "num": [1, 2, 3, 4]})
    test_df = pd.DataFrame({"city": ["Denver", "UnseenCity", None], "num": [5, 6, 7]})

    enc = CategoricalEncoderTransformer(
        "one_hot_encode",
        columns=["city"],
        max_categories=10,
        handle_unknown="ignore",
    ).fit(train_df)

    train_out = enc.transform(train_df)
    test_out = enc.transform(test_df)

    assert list(train_out.columns) == list(test_out.columns)
    assert "city" not in test_out.columns
    # Unseen category row must produce all-zeros across one-hot columns (no crash, no leak).
    ohe_cols = enc.get_feature_names_out()
    assert test_out.loc[1, ohe_cols].sum() == 0.0
    # Missing value maps deterministically to the learned missing indicator column.
    assert test_out.loc[2, ohe_cols].sum() == 1.0


def test_ordinal_encoding_explicit_order_and_unseen_value() -> None:
    train_df = pd.DataFrame({"tier": ["low", "medium", "high", "low"]})
    test_df = pd.DataFrame({"tier": ["high", "unknown_tier", "low"]})

    enc = CategoricalEncoderTransformer(
        "ordinal_encode",
        columns=["tier"],
        categories={"tier": ["low", "medium", "high"]},
        unknown_value=-1,
    ).fit(train_df)

    out = enc.transform(test_df)
    assert out["tier"].tolist() == [2.0, -1.0, 0.0]


def test_one_hot_high_cardinality_cap_and_warning() -> None:
    train_df = pd.DataFrame({"code": [f"c{i}" for i in range(30)]})
    enc = CategoricalEncoderTransformer("one_hot_encode", columns=["code"], max_categories=5).fit(
        train_df
    )
    assert len(enc.get_feature_names_out()) <= 5
    assert len(enc.warnings_) >= 1
