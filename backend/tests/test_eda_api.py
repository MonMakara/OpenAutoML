"""Integration and security tests for the Exploratory Data Analysis REST API."""

import json
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'test_eda.db'}"
    upgrade_to_head(database_url=db_url)
    settings = Settings(
        storage_dir=storage_dir,
        database_url=db_url,
    )
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _upload_sample_csv(client: TestClient) -> str:
    rows = [
        "age,income,city,churn,signup_date",
        "25,50000,Austin,no,2025-01-01",
        "30,60000,Austin,no,2025-01-05",
        "35,70000,Denver,yes,2025-01-10",
        "40,80000,Denver,no,2025-01-15",
        "45,90000,Boston,no,2025-01-20",
        "50,100000,Boston,no,2025-01-25",
        "55,110000,Austin,no,2025-02-01",
        "60,120000,Denver,yes,2025-02-05",
        "65,130000,Boston,no,2025-02-10",
        "70,950000,Austin,no,2025-02-15",
        ",75000,Austin,no,2025-02-20",
        "35,70000,Denver,yes,2025-01-10",
    ]
    csv_bytes = ("\n".join(rows) + "\n").encode()
    res = client.post(
        "/api/datasets/upload",
        files={"file": ("eda_sample.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def test_all_eda_endpoints_return_valid_strict_json(api_client: TestClient) -> None:
    dataset_id = _upload_sample_csv(api_client)

    # 1. Overview
    ov = api_client.get(f"/api/datasets/{dataset_id}/eda/overview")
    assert ov.status_code == 200
    ov_data = json.loads(ov.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert ov_data["row_count"] == 12
    assert ov_data["column_count"] == 5
    assert len(ov_data["descriptive_statistics"]) == 5

    # 2. Univariate
    uni = api_client.post(
        f"/api/datasets/{dataset_id}/eda/univariate",
        json={"column": "income", "bins": 6},
    )
    assert uni.status_code == 200
    assert uni.json()["result"]["histogram"]["bin_count"] == 6

    # 3. Bivariate
    biv = api_client.post(
        f"/api/datasets/{dataset_id}/eda/bivariate",
        json={"x_column": "age", "y_column": "income"},
    )
    assert biv.status_code == 200
    assert biv.json()["result"]["relationship_type"] == "numerical_vs_numerical"

    # 4. Correlation
    corr = api_client.post(
        f"/api/datasets/{dataset_id}/eda/correlation",
        json={"method": "spearman", "threshold": 0.5},
    )
    assert corr.status_code == 200
    assert corr.json()["result"]["method"] == "spearman"

    # 5. Missing values
    mv = api_client.post(f"/api/datasets/{dataset_id}/eda/missing-values", json={})
    assert mv.status_code == 200
    assert mv.json()["result"]["summary"]["total_missing_cells"] == 1

    # 6. Outliers
    out = api_client.post(
        f"/api/datasets/{dataset_id}/eda/outliers",
        json={"method": "both", "iqr_multiplier": 1.5, "z_threshold": 2.5},
    )
    assert out.status_code == 200
    income_out = next(c for c in out.json()["result"]["columns"] if c["column"] == "income")
    assert income_out["iqr"]["outlier_count"] >= 1

    # 7. Target exploration
    tgt = api_client.post(
        f"/api/datasets/{dataset_id}/eda/target",
        json={"target_column": "churn"},
    )
    assert tgt.status_code == 200
    assert tgt.json()["result"]["suggested_task_type"] == "classification"

    # 8. Insights
    ins = api_client.post(
        f"/api/datasets/{dataset_id}/eda/insights",
        json={"target_column": "churn"},
    )
    assert ins.status_code == 200
    assert ins.json()["result"]["total_insights"] >= 1


def test_eda_endpoints_validate_errors_and_hide_internal_paths(api_client: TestClient) -> None:
    dataset_id = _upload_sample_csv(api_client)

    # Invalid UUID -> 422
    bad_id = api_client.get("/api/datasets/not-a-uuid/eda/overview")
    assert bad_id.status_code == 422

    # Missing dataset -> 404
    missing = api_client.get(f"/api/datasets/{uuid4()}/eda/overview")
    assert missing.status_code == 404

    # Unknown column -> 422 without leaking storage paths
    bad_col = api_client.post(
        f"/api/datasets/{dataset_id}/eda/univariate",
        json={"column": "does_not_exist"},
    )
    assert bad_col.status_code == 422
    assert "/storage" not in bad_col.text
    assert "tmp" not in bad_col.text

    # Out-of-bounds parameter -> 422
    bad_bins = api_client.post(
        f"/api/datasets/{dataset_id}/eda/univariate",
        json={"column": "age", "bins": 5000},
    )
    assert bad_bins.status_code == 422

    # Unknown extra field forbidden -> 422
    extra = api_client.post(
        f"/api/datasets/{dataset_id}/eda/correlation",
        json={"method": "pearson", "unexpected_param": True},
    )
    assert extra.status_code == 422

    # Same column bivariate rejected -> 422
    same = api_client.post(
        f"/api/datasets/{dataset_id}/eda/bivariate",
        json={"x_column": "age", "y_column": "age"},
    )
    assert same.status_code == 422
