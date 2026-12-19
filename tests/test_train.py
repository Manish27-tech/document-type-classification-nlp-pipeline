"""Training orchestration on a tiny deterministic dataset."""

from __future__ import annotations

import json

import pandas as pd

from src import train as train_module
from src.generator import build_dataset


def test_train_pipeline_writes_artifacts(tmp_path, monkeypatch):
    rows = pd.DataFrame(build_dataset(train_per_document=30, test_per_document=10, seed=21))
    data = {
        "train": rows[rows["split"] == "train"].drop(columns=["split"]).reset_index(drop=True),
        "test": rows[rows["split"] == "test"].drop(columns=["split"]).reset_index(drop=True),
    }
    monkeypatch.setattr(train_module, "load_dataset", lambda: data)
    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    payload = train_module.train_pipeline(
        cv_folds=2,
        random_state=0,
        artifacts_dir=artifacts,
        reports_dir=reports,
    )
    assert (artifacts / "model.joblib").exists()
    for name in (
        "metrics.json",
        "cv_scores.json",
        "dataset_summary.json",
        "feature_manifest.json",
        "group_importance.json",
        "feature_importance.json",
        "confusion_matrix.png",
        "class_metrics.png",
        "cv_comparison.png",
        "document_support.png",
        "group_importance.png",
        "feature_importance.csv",
    ):
        assert (reports / name).exists()
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["best_model"] == payload["best_model"]
    assert metadata["dataset"]["train_rows"] == 180
    assert payload["examples"]
    assert all(isinstance(value, int) for value in payload["metrics"]["confusion_matrix"][0])


def test_train_pipeline_examples_cover_documents(tmp_path, monkeypatch):
    rows = pd.DataFrame(build_dataset(train_per_document=25, test_per_document=8, seed=5))
    data = {
        "train": rows[rows["split"] == "train"].drop(columns=["split"]).reset_index(drop=True),
        "test": rows[rows["split"] == "test"].drop(columns=["split"]).reset_index(drop=True),
    }
    monkeypatch.setattr(train_module, "load_dataset", lambda: data)
    payload = train_module.train_pipeline(
        cv_folds=2,
        random_state=1,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
    )
    assert len(payload["examples"]) == 6
    assert {example["label"] for example in payload["examples"]} == set(payload["documents"])
    assert all(example["profile"]["text"] for example in payload["examples"])
    assert all(example["top_tokens"] for example in payload["examples"])
