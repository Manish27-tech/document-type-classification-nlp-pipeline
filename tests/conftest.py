"""Shared fixtures for legal-contract-document tests."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.api import create_app
from src.config import CONFIDENCE_BANDS, DOCUMENTS, TARGET
from src.data import split_features_target
from src.evaluate import evaluate_model
from src.explain import document_cues, permutation_importance_table
from src.features import build_pipeline
from src.generator import build_dataset
from src.text import confidence_band, profile_flags


@pytest.fixture(scope="session")
def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(build_dataset(train_per_document=60, test_per_document=15, seed=7))


@pytest.fixture(scope="session")
def fitted_model(sample_frame: pd.DataFrame):
    train = sample_frame[sample_frame["split"] == "train"]
    features, target = split_features_target(train)
    model = build_pipeline(
        LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=0)
    )
    model.fit(features, target)
    return model


@pytest.fixture(scope="session")
def model_payload(sample_frame: pd.DataFrame, fitted_model) -> dict:
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    metrics = evaluate_model(fitted_model, features, target)
    groups, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=1, random_state=0
    )

    examples = []
    for code in ("invoice", "receipt", "purchase_order"):
        matches = test[test[TARGET] == code]
        if matches.empty:
            continue
        record = matches.iloc[0]
        text = str(record["text"])
        row = features.iloc[[test.index.get_loc(matches.index[0])]]
        probability = float(fitted_model.predict_proba(row).max())
        predicted = str(fitted_model.predict(row)[0])
        examples.append(
            {
                "profile": {
                    "text": text,
                    "word_count": int(record["word_count"]),
                    "sentence_count": int(record["sentence_count"]),
                    "field_count": int(record["field_count"]),
                    "amount_count": int(record["amount_count"]),
                    "date_count": int(record["date_count"]),
                    "identifier_count": int(record["identifier_count"]),
                },
                "label": code,
                "verdict": DOCUMENTS[code],
                "predicted": predicted,
                "predicted_verdict": DOCUMENTS[predicted],
                "probability": round(probability, 4),
                "confidence_band": confidence_band(probability, CONFIDENCE_BANDS),
                "profile_flags": profile_flags(text),
                "top_tokens": document_cues(fitted_model, row, text, top_n=6),
            }
        )

    return {
        "model": fitted_model,
        "best_model": "logistic_regression",
        "documents": DOCUMENTS,
        "metrics": metrics,
        "cv_scores": {},
        "group_importance": groups,
        "feature_importance": rows,
        "examples": examples,
        "trained_at": "2026-12-16T00:00:00+00:00",
        "confidence_bands": CONFIDENCE_BANDS,
    }


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, model_payload) -> str:
    path = tmp_path_factory.mktemp("artifacts") / "model.joblib"
    joblib.dump(model_payload, path)
    return str(path)


@pytest.fixture()
def client(model_path: str) -> TestClient:
    return TestClient(create_app(model_path))
