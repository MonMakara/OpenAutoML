"""Step 25B: Performance benchmarks and resource-efficiency tests for dataset splitting (AML-050)."""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.config import SplitConfig
from app.ml_engine.experiments.data_splitter import generate_dataset_split
from app.ml_engine.experiments.preparation_boundaries import prepare_eligible_dataset
from app.ml_engine.experiments.split_quality import analyze_split_quality
from app.services.split_manifest_store import SplitManifestStore


def _make_large_dataframe(n_rows: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    return pd.DataFrame(
        {
            "event_ts": pd.date_range("2020-01-01", periods=n_rows, freq="h").astype(str),
            "entity_id": [f"E{i // 10:04d}" for i in range(n_rows)],
            "f1": rng.normal(0.0, 1.0, size=n_rows),
            "f2": rng.uniform(0.0, 100.0, size=n_rows),
            "f3": [f"cat_{i % 5}" for i in range(n_rows)],
            "unused_wide_text": [f"payload_{i}_" + ("x" * 64) for i in range(n_rows)],
            "label": [int(i % 3) for i in range(n_rows)],
        }
    )


def test_split_generation_and_compact_manifest_storage_on_10k_rows(tmp_path: Path) -> None:
    """Measure split generation latency and manifest disk footprint on 10,000 rows."""
    df = _make_large_dataframe(10_000)
    storage = LocalStorageService(tmp_path / "storage")
    store = SplitManifestStore(storage)

    strategies = [
        SplitConfig(
            mode="train_test",
            strategy="random",
            train_size=0.8,
            test_size=0.2,
            random_state=42,
        ),
        SplitConfig(
            mode="train_validation_test",
            strategy="stratified",
            train_size=0.7,
            validation_size=0.15,
            test_size=0.15,
            random_state=42,
        ),
        SplitConfig(
            mode="train_test",
            strategy="group",
            train_size=0.8,
            test_size=0.2,
            random_state=42,
            group_column="entity_id",
        ),
        SplitConfig(
            mode="train_validation_test",
            strategy="chronological",
            train_size=0.7,
            validation_size=0.15,
            test_size=0.15,
            shuffle=False,
            random_state=42,
            time_column="event_ts",
            temporal_gap=5,
        ),
    ]

    for split_cfg in strategies:
        t0 = time.perf_counter()
        view = prepare_eligible_dataset(
            df,
            target_column="label",
            problem_type="multiclass_classification",
            selected_features=["f1", "f2", "f3"],
            group_column=split_cfg.group_column,
            time_column=split_cfg.time_column,
        )
        split_res = generate_dataset_split(
            view, split_cfg, problem_type="multiclass_classification"
        )
        quality = analyze_split_quality(
            df,
            split_res,
            target_column="label",
            problem_type="multiclass_classification",
            selected_features=["f1", "f2", "f3"],
            group_column=split_cfg.group_column,
            time_column=split_cfg.time_column,
        )
        stored = store.save(
            dataset_id="ds_10k",
            dataset_checksum="a" * 64,
            experiment_version=1,
            split_result=split_res,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        manifest_path = (tmp_path / "storage" / "reports") / stored.storage_key
        manifest_bytes = manifest_path.stat().st_size

        print(
            f"[BENCH 10k rows] strategy={split_cfg.strategy} mode={split_cfg.mode} "
            f"elapsed_ms={elapsed_ms:.1f} manifest_bytes={manifest_bytes}"
        )

        # Compact JSON row-index manifest must stay well below 150 KB for 10,000 rows
        # (vs duplicating ~1 MB+ full dataset) and finish quickly.
        assert manifest_bytes < 150_000
        assert elapsed_ms < 5_000.0
        assert quality["total_dataset_rows"] == 10_000
        assert store.delete(stored.storage_key) is True
