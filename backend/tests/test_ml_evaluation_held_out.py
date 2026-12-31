"""Step 4 tests: Controlled held-out test evaluation, zero refitting & reuse tracking (AML-090)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.storage import LocalStorageService
from app.ml_engine.evaluation.common import EvaluationSourceType
from app.ml_engine.evaluation.exceptions import HeldOutEvaluationError
from app.ml_engine.evaluation.held_out import (
    HeldOutEvaluationConfig,
    compute_evaluation_fingerprint,
    execute_controlled_held_out_evaluation,
)
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentConfig, MetricsConfig, SplitConfig
from app.ml_engine.training.comparison import refit_selected_candidate
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.services.training_artifact_store import TrainingArtifactStore


def test_controlled_held_out_evaluation_requires_confirmation_never_refits_and_tracks_reuse(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, 80),
            "x2": rng.normal(0, 1, 80),
            "target": (rng.normal(0, 1, 80) > 0).astype(int),
        }
    )
    manifest = {
        "train_indices": list(range(60)),
        "validation_indices": [],
        "test_indices": list(range(60, 80)),
    }
    exp = ExperimentConfig(
        name="HeldOut Cls",
        target_column="target",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="stratified", train_size=0.75, test_size=0.25, random_state=42),
        metrics=MetricsConfig(primary_metric="f1"),
    )
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression", hyperparameters={}),
        problem_type="binary_classification",
    )
    refit = refit_selected_candidate(
        df, experiment_config=exp, split_manifest=manifest, candidate=cand
    )
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    saved = store.save_refit_artifact(
        refit,
        training_run_id="run-1",
        candidate_id="cand-1",
        experiment_id="exp-1",
        dataset_id="ds-1",
        dataset_checksum="sha_test",
        split_id="sp-1",
    )
    bundle = store.load_verified_artifact(
        storage_key=saved.storage_key,
        expected_sha256=saved.sha256_checksum,
    )

    # Guard: monkeypatch pipeline.fit to guarantee ZERO refitting on held-out test!
    def _forbid_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("pipeline.fit() must NEVER be called during held-out evaluation!")

    bundle["pipeline"].fit = _forbid_fit

    # 1. Must require explicit confirmation
    with pytest.raises(HeldOutEvaluationError):
        execute_controlled_held_out_evaluation(
            bundle,
            df,
            dataset_id="ds-1",
            dataset_checksum="sha_test",
            experiment_id="exp-1",
            experiment_snapshot_id="snap-1",
            split_id="sp-1",
            split_manifest=manifest,
            artifact_id="art-1",
            target_column="target",
            problem_type="binary_classification",
            config=HeldOutEvaluationConfig(confirmed_final_evaluation=False),
        )

    # 2. First confirmed evaluation succeeds with zero prior reuse warnings
    cfg = HeldOutEvaluationConfig(confirmed_final_evaluation=True)
    res1 = execute_controlled_held_out_evaluation(
        bundle,
        df,
        dataset_id="ds-1",
        dataset_checksum="sha_test",
        experiment_id="exp-1",
        experiment_snapshot_id="snap-1",
        split_id="sp-1",
        split_manifest=manifest,
        artifact_id="art-1",
        target_column="target",
        problem_type="binary_classification",
        config=cfg,
        prior_test_evaluations=[],
    )
    assert res1["provenance"]["evaluation_source"] == EvaluationSourceType.HELD_OUT_TEST.value
    assert res1["provenance"]["n_observations"] == 20
    assert res1["test_reuse_summary"]["previously_evaluated"] is False
    assert res1["immutable"] is True

    # 3. Equivalent config yields identical idempotency fingerprint
    fp_repeat = compute_evaluation_fingerprint(
        dataset_id="ds-1",
        dataset_checksum="sha_test",
        split_id="sp-1",
        artifact_id="art-1",
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        evaluation_config=cfg.model_dump(mode="json"),
    )
    assert fp_repeat == res1["fingerprint"]

    # 4. Subsequent evaluation on the same split emits explicit reuse warning
    res2 = execute_controlled_held_out_evaluation(
        bundle,
        df,
        dataset_id="ds-1",
        dataset_checksum="sha_test",
        experiment_id="exp-1",
        experiment_snapshot_id="snap-1",
        split_id="sp-1",
        split_manifest=manifest,
        artifact_id="art-2",
        target_column="target",
        problem_type="binary_classification",
        config=cfg,
        prior_test_evaluations=[{"evaluation_id": "eval-prev-1", "artifact_id": "art-1"}],
    )
    assert res2["test_reuse_summary"]["previously_evaluated"] is True
    assert res2["test_reuse_summary"]["prior_evaluation_count"] == 1
    assert (
        "no longer a pristine independent evaluation source"
        in res2["test_reuse_summary"]["warning"]
    )
