"""Candidate model registry, cross-validation and selection."""

from __future__ import annotations

import pytest

from src.data import split_features_target
from src.models import build_models, cross_validate_models, select_best_model


def test_build_models_returns_expected_candidates():
    models = build_models()
    assert set(models) == {
        "logistic_regression",
        "linear_svm",
        "sgd_log_loss",
        "multinomial_nb",
    }
    for model in models.values():
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")


def test_cross_validate_models_reports_all_metrics(sample_frame):
    train = sample_frame[sample_frame["split"] == "train"].head(180)
    features, target = split_features_target(train)
    scores = cross_validate_models(build_models(), features, target, cv_folds=2)
    assert set(scores) == set(build_models())
    for metrics in scores.values():
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc"):
            assert 0.0 <= metrics[key] <= 1.0
        assert metrics["log_loss"] >= 0.0
        assert metrics["macro_f1_std"] >= 0.0


def test_select_best_model_uses_requested_metric():
    scores = {
        "first": {"macro_f1": 0.8, "roc_auc": 0.9},
        "second": {"macro_f1": 0.9, "roc_auc": 0.8},
    }
    assert select_best_model(scores, "macro_f1") == "second"
    assert select_best_model(scores, "roc_auc") == "first"


def test_select_best_model_rejects_empty_scores():
    with pytest.raises(ValueError, match="no cross-validation"):
        select_best_model({})
