"""Train and export the legal-contract-document pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np

from .config import (
    ARTIFACTS_DIR,
    CONFIDENCE_BANDS,
    DEFAULT_CV_FOLDS,
    DOCUMENT_CODES,
    DOCUMENTS,
    FEATURE_NAMES,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_dataset, split_features_target
from .evaluate import (
    evaluate_model,
    save_class_metrics,
    save_confusion_matrix,
    save_cv_comparison,
    save_document_support,
)
from .explain import (
    document_cues,
    permutation_importance_table,
    save_feature_importance,
    save_group_importance,
)
from .features import feature_manifest
from .models import build_models, cross_validate_models, select_best_model
from .text import confidence_band, profile_flags
from .utils import save_json, seed_everything, timer


def _examples(features, target, probabilities, model) -> list[dict]:
    examples = []
    target = np.asarray(target)
    for code in DOCUMENT_CODES:
        matches = np.where(target == code)[0]
        if not len(matches):
            continue
        index = int(matches[0])
        for candidate in matches:
            candidate = int(candidate)
            if str(model.predict(features.iloc[[candidate]])[0]) == code:
                index = candidate
                break
        profile = features.iloc[index].to_dict()
        text = str(profile["text"])
        row = features.iloc[[index]]
        probability = float(np.max(probabilities[index]))
        predicted = str(model.predict(row)[0])
        examples.append(
            {
                "profile": {
                    "text": text,
                    "word_count": int(profile["word_count"]),
                    "sentence_count": int(profile["sentence_count"]),
                    "field_count": int(profile["field_count"]),
                    "amount_count": int(profile["amount_count"]),
                    "date_count": int(profile["date_count"]),
                    "identifier_count": int(profile["identifier_count"]),
                },
                "label": code,
                "verdict": DOCUMENTS[code],
                "predicted": predicted,
                "predicted_verdict": DOCUMENTS[predicted],
                "probability": round(probability, 4),
                "confidence_band": confidence_band(probability, CONFIDENCE_BANDS),
                "profile_flags": profile_flags(text),
                "top_tokens": document_cues(model, row, text, top_n=6),
            }
        )
    return examples


def train_pipeline(
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    seed_everything(random_state)
    data = load_dataset()
    summary = dataset_summary(data)
    x_train, y_train = split_features_target(data["train"])
    x_test, y_test = split_features_target(data["test"])
    assert list(x_train.columns) == FEATURE_NAMES

    models = build_models(random_state=random_state)
    with timer("cross-validation"):
        cv_scores = cross_validate_models(models, x_train, y_train, cv_folds=cv_folds)
    best_name = select_best_model(cv_scores)
    best_model = models[best_name]
    with timer("final fit"):
        best_model.fit(x_train, y_train)

    metrics = evaluate_model(best_model, x_test, y_test)
    probabilities = best_model.predict_proba(x_test)
    with timer("permutation importance"):
        groups, feature_rows = permutation_importance_table(
            best_model, x_test, y_test, random_state=random_state
        )
    examples = _examples(x_test, y_test, probabilities, best_model)
    trained_at = datetime.now(timezone.utc).isoformat()

    artifacts = Path(artifacts_dir)
    reports = Path(reports_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    save_json(cv_scores, reports / "cv_scores.json")
    save_json(metrics, reports / "metrics.json")
    save_json(summary, reports / "dataset_summary.json")
    save_json(feature_manifest(), reports / "feature_manifest.json")
    save_json(groups, reports / "group_importance.json")
    save_json(feature_rows, reports / "feature_importance.json")
    save_confusion_matrix(metrics["confusion_matrix"], reports / "confusion_matrix.png")
    save_class_metrics(metrics["per_class"], reports / "class_metrics.png")
    save_cv_comparison(cv_scores, reports / "cv_comparison.png")
    save_document_support(summary, reports / "document_support.png")
    save_group_importance(groups, reports / "group_importance.png")
    save_feature_importance(feature_rows, reports / "feature_importance.csv")

    metadata = {
        "project": "legal-contract-document-nlp-pipeline",
        "task": "six-document synthetic contract classification",
        "documents": DOCUMENTS,
        "best_model": best_name,
        "trained_at": trained_at,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "dataset": summary,
        "features": feature_manifest(),
        "cv_scores": cv_scores,
        "metrics": metrics,
        "group_importance": groups,
        "feature_importance": feature_rows,
    }
    payload = {
        "model": best_model,
        "best_model": best_name,
        "documents": DOCUMENTS,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "group_importance": groups,
        "feature_importance": feature_rows,
        "examples": examples,
        "trained_at": trained_at,
        "confidence_bands": CONFIDENCE_BANDS,
    }
    joblib.dump(payload, artifacts / "model.joblib")
    save_json(metadata, artifacts / "metadata.json")

    print(f"best model: {best_name}")
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "log_loss"):
        print(f"holdout {key}: {metrics[key]:.4f}")
    print(f"reports: {reports}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the legal contract document classification pipeline")
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    train_pipeline(cv_folds=args.cv_folds, random_state=args.random_state)


if __name__ == "__main__":
    main()
