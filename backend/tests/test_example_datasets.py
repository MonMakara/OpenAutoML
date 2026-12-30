"""Validation tests ensuring bundled synthetic example datasets load and profile cleanly."""

import json

from app.core.config import PROJECT_ROOT
from app.ml_engine.dataset_analyzer import analyze_dataset
from app.ml_engine.dataset_loader import get_dataset_preview, load_dataset
from app.schemas.dataset import DatasetAnalysis, DatasetPreview


def test_synthetic_csv_example_loads_previews_and_profiles_expected_features():
    csv_path = PROJECT_ROOT / "examples" / "sample_mixed_profile.csv"
    df = load_dataset(csv_path)

    preview = DatasetPreview(**get_dataset_preview(df, num_rows=5, offset=0))
    assert preview.total_rows == 8
    assert preview.preview_rows == 5
    assert json.dumps(preview.model_dump(mode="json"), allow_nan=False)

    analysis = DatasetAnalysis(**analyze_dataset(df))
    assert json.dumps(analysis.model_dump(mode="json"), allow_nan=False)
    assert analysis.row_count == 8
    assert analysis.column_count == 7
    assert analysis.duplicate_row_count == 1
    assert analysis.total_missing_values == 3
    assert "order_date" in analysis.datetime_columns
    assert "is_promoted" in analysis.boolean_columns
    assert "notes" in analysis.text_columns
    assert "source_system" in analysis.quality_indicators.constant_columns


def test_synthetic_xlsx_example_loads_previews_and_detects_mixed_types():
    xlsx_path = PROJECT_ROOT / "examples" / "sample_retail_metrics.xlsx"
    df = load_dataset(xlsx_path)

    preview = DatasetPreview(**get_dataset_preview(df, num_rows=6, offset=0))
    assert preview.total_rows == 6
    assert json.dumps(preview.model_dump(mode="json"), allow_nan=False)

    analysis = DatasetAnalysis(**analyze_dataset(df))
    assert json.dumps(analysis.model_dump(mode="json"), allow_nan=False)
    assert analysis.duplicate_row_count == 1
    assert analysis.total_missing_values == 4  # 1 revenue + 1 department + 2 'N/A' in mixed_code
    assert "record_date" in analysis.datetime_columns
    assert "is_active" in analysis.boolean_columns
    assert "batch_tag" in analysis.quality_indicators.constant_columns
    assert "mixed_code" in analysis.quality_indicators.mixed_type_columns
