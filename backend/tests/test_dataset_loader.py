"""Unit tests for CSV and XLSX dataset loading and preview helpers."""

import json

import pandas as pd
import pytest

from app.ml_engine.dataset_loader import get_dataset_preview, load_dataset
from app.ml_engine.exceptions import (
    DatasetParseError,
    DatasetTooLargeError,
    EmptyDatasetError,
    UnsupportedFileTypeError,
)
from app.schemas.dataset import DatasetPreview


def test_load_valid_csv(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(" age , city , target \n25,Boston,1\n30,Seattle,0\n", encoding="utf-8")

    df = load_dataset(csv_file)

    assert list(df.columns) == ["age", "city", "target"]
    assert len(df) == 2
    assert df.loc[0, "city"] == "Boston"


def test_load_valid_xlsx(tmp_path):
    xlsx_file = tmp_path / "sample.xlsx"
    source_df = pd.DataFrame(
        {
            "price": [10.5, 20.0, 30.25],
            "category": ["A", "B", "A"],
        }
    )
    source_df.to_excel(xlsx_file, index=False, engine="openpyxl")

    loaded_df = load_dataset(xlsx_file)

    assert list(loaded_df.columns) == ["price", "category"]
    assert len(loaded_df) == 3
    assert loaded_df.loc[1, "price"] == 20.0


def test_load_missing_file_raises_file_not_found(tmp_path):
    missing_file = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        load_dataset(missing_file)


def test_load_unsupported_extension_raises_error(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello,world\n1,2\n", encoding="utf-8")

    with pytest.raises(UnsupportedFileTypeError):
        load_dataset(txt_file)


def test_load_empty_file_raises_error(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(EmptyDatasetError):
        load_dataset(empty_file)


def test_load_header_only_csv_raises_empty_error(tmp_path):
    header_only = tmp_path / "header_only.csv"
    header_only.write_text("col_a,col_b\n", encoding="utf-8")

    with pytest.raises(EmptyDatasetError):
        load_dataset(header_only)


def test_load_file_exceeding_max_size_raises_error(tmp_path):
    csv_file = tmp_path / "too_big.csv"
    csv_file.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    with pytest.raises(DatasetTooLargeError):
        load_dataset(csv_file, max_size_bytes=5)


def test_load_corrupted_xlsx_raises_parse_error(tmp_path):
    bad_xlsx = tmp_path / "broken.xlsx"
    bad_xlsx.write_bytes(b"not a valid xlsx zip archive")

    with pytest.raises(DatasetParseError):
        load_dataset(bad_xlsx)


def test_get_dataset_preview_handles_missing_values_and_json():
    df = pd.DataFrame(
        {
            "score": [1.5, None, 3.0],
            "label": ["yes", "no", None],
        }
    )

    preview = get_dataset_preview(df, num_rows=2)
    validated = DatasetPreview(**preview)

    assert validated.columns == ["score", "label"]
    assert validated.total_rows == 3
    assert validated.preview_rows == 2
    assert validated.rows[1]["score"] is None
    assert json.dumps(preview)


def test_get_dataset_preview_rejects_non_positive_num_rows():
    df = pd.DataFrame({"a": [1, 2]})

    with pytest.raises(ValueError):
        get_dataset_preview(df, num_rows=0)
