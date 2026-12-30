"""Step 1 tests: Shared training architecture, enums, exceptions, and fold-fit isolation."""

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.preprocessing.pipeline_builder import build_preprocessing_pipeline
from app.ml_engine.training import (
    MAX_ARTIFACT_SIZE_BYTES,
    MAX_CANDIDATE_MODELS_PER_RUN,
    CandidateStatus,
    EvaluationSource,
    ModelDependencyError,
    ModelNotFoundError,
    TrainingError,
    TrainingProfile,
    TrainingRunStatus,
    TrainingStage,
)
from app.ml_engine.training.common import TERMINAL_RUN_STATUSES


def test_training_status_and_exception_hierarchy() -> None:
    assert TrainingRunStatus.COMPLETED.value in TERMINAL_RUN_STATUSES
    assert TrainingRunStatus.RUNNING.value not in TERMINAL_RUN_STATUSES
    assert CandidateStatus.COMPLETED.value == "completed"
    assert TrainingStage.TRAINING_CANDIDATES.value == "training_candidates"
    assert EvaluationSource.CROSS_VALIDATION.value == "cross_validation"
    assert TrainingProfile.BALANCED.value == "balanced"
    assert MAX_CANDIDATE_MODELS_PER_RUN >= 10
    assert MAX_ARTIFACT_SIZE_BYTES > 0
    assert issubclass(ModelNotFoundError, TrainingError)
    assert issubclass(ModelDependencyError, TrainingError)


def test_tabular_preprocessor_fits_independently_across_folds() -> None:
    """Audit verification: distinct fold preprocessors never share learned state."""
    cfg = PreprocessingConfig(
        name="Fold Test",
        target_column="y",
        steps=[
            PreprocessingStepConfig(
                id="imp",
                category="missing_values",
                operation="impute_median",
                columns=["x"],
                params={},
            ),
            PreprocessingStepConfig(
                id="scl",
                category="scaling",
                operation="standard_scale",
                columns=["x"],
                params={},
            ),
        ],
    )
    fold1 = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]})
    fold2 = pd.DataFrame({"x": [100.0, 200.0, 300.0, np.nan]})
    val = pd.DataFrame({"x": [np.nan, 10.0]})

    p1 = build_preprocessing_pipeline(cfg).fit(fold1)
    p2 = build_preprocessing_pipeline(cfg).fit(fold2)

    out1 = p1.transform(val)
    out2 = p2.transform(val)
    assert not np.isclose(out1["x"].iloc[1], out2["x"].iloc[1])
