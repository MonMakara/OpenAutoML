"""Performance, bounded sampling, and caching tests for Milestone 4 preprocessing."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.migrations import upgrade_to_head
from app.main import create_app


def test_preprocessing_options_cache_hits_and_delete_invalidation(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'prep_perf.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))

    with TestClient(app, raise_server_exceptions=False) as client:
        up = client.post(
            "/api/datasets/upload",
            files={"file": ("small.csv", b"a,b\n1,x\n2,y\n3,x\n", "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        assert client.get(f"/api/datasets/{ds_id}/preprocessing/options").status_code == 200
        hits_before = app.state.preprocessing_cache.hits
        assert client.get(f"/api/datasets/{ds_id}/preprocessing/options").status_code == 200
        assert app.state.preprocessing_cache.hits == hits_before + 1

        # Deleting dataset immediately returns 404 (never stale cache).
        assert client.delete(f"/api/datasets/{ds_id}").status_code == 200
        assert client.get(f"/api/datasets/{ds_id}/preprocessing/options").status_code == 404


def test_preprocessing_preview_samples_deterministically_on_10k_rows(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    db_url = f"sqlite:///{tmp_path / 'prep_10k.db'}"
    upgrade_to_head(database_url=db_url)
    app = create_app(Settings(storage_dir=storage_dir, database_url=db_url))

    rng = np.random.default_rng(77)
    n = 10_000
    df = pd.DataFrame(
        {
            "x": np.round(rng.normal(50, 10, size=n), 2),
            "cat": rng.choice(["A", "B", "C", "D"], size=n),
            "target": rng.choice(["no", "yes"], size=n),
        }
    )
    df.loc[0:50, "x"] = np.nan

    with TestClient(app, raise_server_exceptions=False) as client:
        up = client.post(
            "/api/datasets/upload",
            files={"file": ("large_prep.csv", df.to_csv(index=False).encode(), "text/csv")},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        recs = client.post(
            f"/api/datasets/{ds_id}/preprocessing/recommendations",
            json={"target_column": "target"},
        )
        assert recs.status_code == 200
        cfg = recs.json()["suggested_config"]

        t0 = time.perf_counter()
        prev = client.post(
            f"/api/datasets/{ds_id}/preprocessing/preview",
            json={"config": cfg, "max_sample_rows": 1000, "display_rows": 10},
        )
        elapsed = time.perf_counter() - t0
        assert prev.status_code == 200
        body = prev.json()
        assert body["sampling"]["sampled"] is True
        assert body["sampling"]["original_count"] == n
        assert body["sampling"]["analyzed_count"] == 1000
        assert len(body["processed_sample"]["rows"]) == 10
        assert elapsed < 10.0
