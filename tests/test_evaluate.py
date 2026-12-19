"""Multiclass metrics and report figures."""

from __future__ import annotations

from src.config import DOCUMENT_CODES
from src.data import split_features_target
from src.evaluate import (
    evaluate_model,
    save_class_metrics,
    save_confusion_matrix,
    save_cv_comparison,
    save_document_support,
)


def _test_split(sample_frame):
    test = sample_frame[sample_frame["split"] == "test"]
    return split_features_target(test)


def test_evaluate_model_reports_multiclass_metrics(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["log_loss"] >= 0.0
    assert metrics["labels"] == DOCUMENT_CODES


def test_confusion_matrix_matches_holdout_size(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    matrix = metrics["confusion_matrix"]
    assert len(matrix) == 6 and all(len(row) == 6 for row in matrix)
    assert sum(sum(row) for row in matrix) == len(target)


def test_per_class_report_has_every_document(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    assert [row["code"] for row in metrics["per_class"]] == DOCUMENT_CODES
    assert sum(row["support"] for row in metrics["per_class"]) == len(target)
    assert all(0.0 <= row["f1"] <= 1.0 for row in metrics["per_class"])


def test_top_confusions_are_sorted(sample_frame, fitted_model):
    features, target = _test_split(sample_frame)
    confusions = evaluate_model(fitted_model, features, target)["top_confusions"]
    assert confusions == sorted(confusions, key=lambda item: item["count"], reverse=True)
    assert all(item["observed"] != item["predicted"] for item in confusions)


def test_report_artifacts_are_written(sample_frame, fitted_model, tmp_path):
    features, target = _test_split(sample_frame)
    metrics = evaluate_model(fitted_model, features, target)
    scores = {"logistic_regression": {"macro_f1": 0.9, "roc_auc": 0.91}}
    summary = {
        "documents": [
            {"name": "Confidentiality", "train_rows": 60, "test_rows": 15},
            {"name": "Termination", "train_rows": 60, "test_rows": 15},
        ]
    }
    files = [
        save_confusion_matrix(metrics["confusion_matrix"], tmp_path / "cm.png"),
        save_class_metrics(metrics["per_class"], tmp_path / "classes.png"),
        save_cv_comparison(scores, tmp_path / "cv.png"),
        save_document_support(summary, tmp_path / "support.png"),
    ]
    for path in files:
        assert path.exists() and path.stat().st_size > 0
