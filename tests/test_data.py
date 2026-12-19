"""Dataset loading and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import DOCUMENT_CODES, FEATURE_NAMES, TARGET
from src.data import dataset_summary, load_dataset, split_features_target


def _write(frame: pd.DataFrame, path) -> str:
    frame.to_csv(path, index=False)
    return str(path)


def test_load_dataset_splits_rows(sample_frame, tmp_path):
    loaded = load_dataset(_write(sample_frame, tmp_path / "documents.csv"))
    assert set(loaded) == {"train", "test"}
    assert len(loaded["train"]) == 360
    assert len(loaded["test"]) == 90
    assert "split" not in loaded["train"].columns


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "absent.csv")


def test_load_dataset_rejects_missing_column(sample_frame, tmp_path):
    frame = sample_frame.drop(columns=["date_count"])
    with pytest.raises(ValueError, match="missing columns"):
        load_dataset(_write(frame, tmp_path / "documents.csv"))


def test_load_dataset_rejects_unknown_split(sample_frame, tmp_path):
    frame = sample_frame.copy()
    frame.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="split column"):
        load_dataset(_write(frame, tmp_path / "documents.csv"))


def test_load_dataset_rejects_unsupported_document(sample_frame, tmp_path):
    frame = sample_frame.copy()
    frame.loc[0, TARGET] = "resume"
    with pytest.raises(ValueError, match="supported document"):
        load_dataset(_write(frame, tmp_path / "documents.csv"))


def test_load_dataset_rejects_empty_document(sample_frame, tmp_path):
    frame = sample_frame.copy()
    frame.loc[0, "text"] = "   "
    with pytest.raises(ValueError, match="empty document"):
        load_dataset(_write(frame, tmp_path / "documents.csv"))


def test_load_dataset_rejects_missing_feature_value(sample_frame, tmp_path):
    frame = sample_frame.copy()
    frame.loc[0, "field_count"] = None
    with pytest.raises(ValueError, match="missing feature values"):
        load_dataset(_write(frame, tmp_path / "documents.csv"))


def test_split_features_target_shapes(sample_frame):
    features, target = split_features_target(sample_frame)
    assert list(features.columns) == FEATURE_NAMES
    assert len(features) == len(target) == len(sample_frame)
    assert set(target.unique()).issubset(set(DOCUMENT_CODES))


def test_dataset_summary_counts_match_split(sample_frame):
    summary = dataset_summary(
        {
            "train": sample_frame[sample_frame["split"] == "train"].reset_index(drop=True),
            "test": sample_frame[sample_frame["split"] == "test"].reset_index(drop=True),
        }
    )
    assert summary["train_rows"] == 360
    assert summary["test_rows"] == 90
    assert summary["document_count"] == 6
    assert sum(item["train_rows"] for item in summary["documents"]) == 360
    assert summary["mean_word_count_train"] > 20
    assert 0 < summary["field_rate_train"] < 1
