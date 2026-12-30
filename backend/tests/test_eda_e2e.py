"""End-to-end verification tests covering the complete Milestone 3 EDA workflow."""

import hashlib
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


@pytest.fixture()
def e2e_env(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'e2e_eda.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield app, client, storage_dir


def test_complete_end_to_end_eda_workflow_csv(e2e_env) -> None:
    _, client, storage_dir = e2e_env

    # Rich synthetic dataset covering numeric, skewed/outlier, correlated, categorical,
    # boolean, datetime, missing, duplicate, constant, and imbalanced target columns.
    dates = pd.date_range("2025-01-01", periods=24, freq="7D").strftime("%Y-%m-%d").tolist()
    base_x = np.arange(1, 25, dtype=float)
    df = pd.DataFrame(
        {
            "age": base_x + 20.0,
            "income": (base_x * 2000.0 + 30000.0).tolist(),
            "skewed_spend": [10.0] * 18 + [20.0, 30.0, 50.0, 120.0, 400.0, 5000.0],
            "region": (["North", "South", "East", "West"] * 6),
            "is_active": ([True, True, False, True] * 6),
            "signup_date": dates,
            "constant_col": ["same"] * 24,
            "all_missing": [np.nan] * 24,
            "churn": (["no"] * 20 + ["yes"] * 4),
        }
    )
    df.loc[2, "age"] = np.nan
    df.loc[5, "region"] = None
    # Append one exact duplicate row.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    csv_bytes = df.to_csv(index=False).encode()
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("e2e_full.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    stored = list((storage_dir / "datasets").glob("*"))[0]
    sha_before = hashlib.sha256(stored.read_bytes()).hexdigest()

    # 1. Overview
    ov = client.get(f"/api/datasets/{ds_id}/eda/overview")
    assert ov.status_code == 200
    assert ov.json()["row_count"] == 25
    assert ov.json()["duplicate_row_count"] == 1

    # 2. Univariate across all 4 types
    for col in ["income", "region", "is_active", "signup_date"]:
        u = client.post(f"/api/datasets/{ds_id}/eda/univariate", json={"column": col})
        assert u.status_code == 200, f"Univariate failed for {col}: {u.text}"

    # 3. Bivariate across all 4 relationship types
    for x_col, y_col, expected in [
        ("age", "income", "numerical_vs_numerical"),
        ("income", "region", "numerical_vs_categorical"),
        ("region", "churn", "categorical_vs_categorical"),
        ("signup_date", "income", "datetime_vs_numerical"),
    ]:
        b = client.post(
            f"/api/datasets/{ds_id}/eda/bivariate",
            json={"x_column": x_col, "y_column": y_col},
        )
        assert b.status_code == 200, f"Bivariate failed for {x_col}/{y_col}: {b.text}"
        assert b.json()["result"]["relationship_type"] == expected

    # 4. Correlation (Pearson & Spearman)
    for method in ["pearson", "spearman"]:
        c = client.post(
            f"/api/datasets/{ds_id}/eda/correlation",
            json={"method": method, "threshold": 0.7},
        )
        assert c.status_code == 200
        high_pairs = {
            (p["column_a"], p["column_b"]) for p in c.json()["result"]["high_correlations"]
        }
        assert ("age", "income") in high_pairs or ("income", "age") in high_pairs

    # 5. Missing values
    mv = client.post(f"/api/datasets/{ds_id}/eda/missing-values", json={})
    assert mv.status_code == 200
    assert mv.json()["result"]["summary"]["total_missing_cells"] == 27  # 25 in all_missing + 2

    # 6. Outliers
    out = client.post(f"/api/datasets/{ds_id}/eda/outliers", json={"method": "both"})
    assert out.status_code == 200
    spend_out = next(
        col for col in out.json()["result"]["columns"] if col["column"] == "skewed_spend"
    )
    assert spend_out["iqr"]["outlier_count"] >= 1
    assert spend_out["zscore"]["outlier_count"] >= 1

    # 7. Target exploration (classification + regression)
    t_cls = client.post(f"/api/datasets/{ds_id}/eda/target", json={"target_column": "churn"})
    assert t_cls.status_code == 200
    assert t_cls.json()["result"]["suggested_task_type"] == "classification"
    assert t_cls.json()["result"]["classification"]["imbalance_level"] == "severe"

    t_reg = client.post(f"/api/datasets/{ds_id}/eda/target", json={"target_column": "income"})
    assert t_reg.status_code == 200
    assert t_reg.json()["result"]["suggested_task_type"] == "regression"

    # 8. Deterministic insights
    ins = client.post(f"/api/datasets/{ds_id}/eda/insights", json={"target_column": "churn"})
    assert ins.status_code == 200
    insight_ids = {i["id"] for i in ins.json()["result"]["insights"]}
    assert "dataset_duplicate_rows" in insight_ids
    assert "col_all_missing_all_missing" in insight_ids
    assert "col_constant_constant_col" in insight_ids

    # 9. Export JSON and CSV
    exp_json = client.post(
        f"/api/datasets/{ds_id}/eda/export",
        json={"format": "json", "target_column": "churn"},
    )
    assert exp_json.status_code == 200
    parsed = json.loads(
        exp_json.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))
    )
    assert parsed["raw_data_excluded"] is True

    exp_csv = client.post(f"/api/datasets/{ds_id}/eda/export", json={"format": "csv"})
    assert exp_csv.status_code == 200
    assert "column_name" in exp_csv.text

    # 10. Original dataset file must remain byte-for-byte unchanged.
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == sha_before


def test_eda_workflow_on_small_xlsx_and_mixed_columns(e2e_env) -> None:
    _, client, _ = e2e_env
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0],
            "mixed": ["100", 200],
            "const": ["only", "only"],
        }
    )
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)

    up = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "tiny_mixed.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    ov = client.get(f"/api/datasets/{ds_id}/eda/overview")
    assert ov.status_code == 200
    assert ov.json()["row_count"] == 2

    ins = client.post(f"/api/datasets/{ds_id}/eda/insights", json={})
    assert ins.status_code == 200
    assert client.post(f"/api/datasets/{ds_id}/eda/outliers", json={}).status_code == 200
    assert client.post(f"/api/datasets/{ds_id}/eda/correlation", json={}).status_code == 200
