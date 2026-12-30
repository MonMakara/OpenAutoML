"""Performance, caching, and resource-bound tests for Exploratory Data Analysis."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app
from app.services.eda_service import EDACache


def test_eda_cache_eviction_respects_max_entries() -> None:
    cache = EDACache(max_entries=2)
    cache.set(("k1",), {"a": 1})
    cache.set(("k2",), {"a": 2})
    assert cache.get(("k1",)) == {"a": 1}  # promote k1
    cache.set(("k3",), {"a": 3})  # evicts k2
    assert len(cache) == 2
    assert cache.get(("k2",)) is None
    assert cache.get(("k1",)) == {"a": 1}
    assert cache.get(("k3",)) == {"a": 3}


def test_eda_cache_hits_and_delete_invalidation(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'perf.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))

    with TestClient(app, raise_server_exceptions=False) as client:
        csv_bytes = b"a,b\n1,2\n3,4\n5,6\n7,8\n"
        res = client.post(
            "/api/datasets/upload",
            files={"file": ("cache_test.csv", csv_bytes, "text/csv")},
        )
        assert res.status_code == 201
        ds_id = res.json()["id"]

        # First call -> cache miss; second call -> cache hit.
        r1 = client.get(f"/api/datasets/{ds_id}/eda/overview")
        assert r1.status_code == 200
        assert app.state.eda_cache.misses >= 1
        hits_before = app.state.eda_cache.hits

        r2 = client.get(f"/api/datasets/{ds_id}/eda/overview")
        assert r2.status_code == 200
        assert app.state.eda_cache.hits == hits_before + 1

        # Deleting dataset must immediately return 404 (never stale cached data).
        del_res = client.delete(f"/api/datasets/{ds_id}")
        assert del_res.status_code == 200
        r3 = client.get(f"/api/datasets/{ds_id}/eda/overview")
        assert r3.status_code == 404


def test_eda_bounded_payloads_on_10k_row_dataset(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'perf_10k.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))

    rng = np.random.default_rng(123)
    n = 10_000
    x = rng.normal(50.0, 10.0, size=n)
    df = pd.DataFrame(
        {
            "x": np.round(x, 2),
            "y": np.round(x * 1.5 + rng.normal(0, 2, size=n), 2),
            "cat": rng.choice(["north", "south", "east", "west"], size=n),
        }
    )
    csv_bytes = df.to_csv(index=False).encode()

    with TestClient(app, raise_server_exceptions=False) as client:
        up = client.post(
            "/api/datasets/upload",
            files={"file": ("large_10k.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        t0 = time.perf_counter()
        biv = client.post(
            f"/api/datasets/{ds_id}/eda/bivariate",
            json={"x_column": "x", "y_column": "y", "max_points": 500},
        )
        elapsed = time.perf_counter() - t0
        assert biv.status_code == 200
        payload = biv.json()["result"]
        assert payload["sampling"]["sampled"] is True
        assert payload["sampling"]["original_count"] == n
        assert len(payload["points"]) == 500
        assert elapsed < 10.0

        mv = client.post(
            f"/api/datasets/{ds_id}/eda/missing-values",
            json={"max_matrix_rows": 100},
        )
        assert mv.status_code == 200
        mv_matrix = mv.json()["result"]["missingness_matrix"]
        assert mv_matrix["sampling"]["sampled"] is True
        assert len(mv_matrix["matrix"]) == 100
