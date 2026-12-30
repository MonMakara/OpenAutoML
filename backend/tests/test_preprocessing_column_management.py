"""Tests for column management operations and identifier candidate advisory detection."""

import pandas as pd
import pytest

from app.ml_engine.preprocessing.column_management import (
    ColumnManagerTransformer,
    detect_identifier_candidates,
)
from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
    PreprocessingDomainError,
)


def test_include_exclude_rename_and_type_conversions() -> None:
    df = pd.DataFrame(
        {
            "age_str": ["25", "30", "bad"],
            "flag_str": ["yes", "no", "true"],
            "date_str": ["2025-01-01", "2025-02-01", "2025-03-01"],
            "target": [0, 1, 0],
        }
    )

    # Rename prevents collisions and preserves mapping.
    ren = ColumnManagerTransformer(
        "rename_columns", mapping={"age_str": "age"}, target_column="target"
    ).fit(df)
    renamed = ren.transform(df)
    assert "age" in renamed.columns
    assert ren.original_mapping_["age_str"] == "age"

    # Strict numerical conversion fails loudly on "bad" (no silent information loss).
    with pytest.raises(PreprocessingDomainError):
        ColumnManagerTransformer(
            "convert_type", columns=["age_str"], target_type="numerical", on_error="raise"
        ).fit_transform(df)

    # Explicit coerce reports exact failure count.
    coercer = ColumnManagerTransformer(
        "convert_type", columns=["age_str"], target_type="numerical", on_error="coerce"
    ).fit(df)
    coerced = coercer.transform(df)
    assert coercer.conversion_failures_["age_str"] == 1
    assert pd.isna(coerced["age_str"].iloc[2])

    # Boolean and datetime conversions succeed cleanly.
    bool_out = ColumnManagerTransformer(
        "convert_type", columns=["flag_str"], target_type="boolean"
    ).fit_transform(df)
    assert bool_out["flag_str"].tolist() == [True, False, True]

    dt_out = ColumnManagerTransformer(
        "convert_type", columns=["date_str"], target_type="datetime"
    ).fit_transform(df)
    assert pd.api.types.is_datetime64_any_dtype(dt_out["date_str"])

    # Protected target cannot be excluded or renamed; duplicate renames rejected.
    with pytest.raises(PreprocessingCompatibilityError):
        ColumnManagerTransformer("exclude_columns", columns=["target"], target_column="target").fit(
            df
        )
    with pytest.raises(PreprocessingConfigError):
        ColumnManagerTransformer(
            "rename_columns", mapping={"age_str": "flag_str"}, target_column="target"
        ).fit(df)


def test_identifier_candidate_detection_is_advisory_only() -> None:
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i}" for i in range(15)],
            "amount": [10.0 + i for i in range(15)],
            "segment": ["A", "B", "C"] * 5,
        }
    )
    candidates = detect_identifier_candidates(df)
    assert [c["column"] for c in candidates] == ["customer_id"]
    assert "customer_id" in df.columns  # never removed automatically
