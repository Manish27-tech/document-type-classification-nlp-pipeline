"""Inference for legal contract document classification."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import CONFIDENCE_BANDS, DOCUMENTS, FEATURE_NAMES, MODEL_PATH
from .explain import document_cues
from .text import compute_document_stats, confidence_band, profile_flags


class DocumentPredictor:
    def __init__(self, payload: dict):
        self.model = payload["model"]
        self.best_model = payload.get("best_model", "unknown")
        self.documents = {
            str(key): value for key, value in payload.get("documents", DOCUMENTS).items()
        }
        self.metrics = payload.get("metrics", {})
        self.groups = payload.get("group_importance", [])
        self.feature_importance = payload.get("feature_importance", [])
        self.examples = payload.get("examples", [])
        self.trained_at = payload.get("trained_at", "")
        self.confidence_bands = payload.get("confidence_bands", CONFIDENCE_BANDS)

    @classmethod
    def from_file(cls, path: str | Path = MODEL_PATH) -> "DocumentPredictor":
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )
        return cls(joblib.load(model_path))

    @staticmethod
    def _frame(text: str) -> pd.DataFrame:
        stats = compute_document_stats(text)
        return pd.DataFrame([{"text": text, **stats}])[FEATURE_NAMES]

    def predict_records(self, records: list[dict]) -> list[dict]:
        if not records:
            return []
        texts = [str(record["text"]) for record in records]
        frame = pd.concat([self._frame(text) for text in texts], ignore_index=True)
        probabilities = self.model.predict_proba(frame)
        classes = [str(code) for code in self.model.classes_]
        top_drivers = self.feature_importance[:5]
        output = []
        for text, frame_row, row in zip(
            texts, [self._frame(text) for text in texts], probabilities, strict=True
        ):
            best = int(np.argmax(row))
            code = classes[best]
            confidence = float(row[best])
            distribution = {
                class_code: round(float(probability), 4)
                for class_code, probability in sorted(
                    zip(classes, row, strict=True), key=lambda item: item[1], reverse=True
                )
            }
            output.append(
                {
                    "code": code,
                    "document": self.documents.get(code, code),
                    "confidence": round(confidence, 4),
                    "confidence_band": confidence_band(confidence, self.confidence_bands),
                    "probabilities": distribution,
                    "profile_flags": profile_flags(text),
                    "text_stats": compute_document_stats(text),
                    "top_drivers": top_drivers,
                    "top_tokens": document_cues(self.model, frame_row, text, top_n=8),
                }
            )
        return output

    def predict_record(self, record: dict) -> dict:
        return self.predict_records([record])[0]

    def info(self) -> dict:
        return {
            "best_model": self.best_model,
            "metrics": self.metrics,
            "group_importance": self.groups,
            "feature_importance": self.feature_importance,
            "examples": self.examples,
            "documents": self.documents,
            "trained_at": self.trained_at,
        }


def load_predictor(path: str | Path = MODEL_PATH) -> DocumentPredictor:
    return DocumentPredictor.from_file(path)
