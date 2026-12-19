"""Inference wrapper and artifact loading."""

from __future__ import annotations

import pytest

from src.config import DOCUMENT_CODES
from src.predict import DocumentPredictor, load_predictor

SAMPLE_EXCERPT = (
    "Invoice INV-8842 issued to Acme Corp with a total of $1,250.00 due by 2026-11-03. "
    "Line items include consulting services, licensing fees and applicable taxes. "
    "Please reference invoice INV-8842 on all remittance advice and payments."
)


def test_predict_record_returns_expected_fields(model_payload):
    predictor = DocumentPredictor(model_payload)
    result = predictor.predict_record({"text": SAMPLE_EXCERPT})
    assert set(result) >= {
        "code",
        "document",
        "confidence",
        "confidence_band",
        "probabilities",
        "profile_flags",
        "text_stats",
        "top_drivers",
        "top_tokens",
    }
    assert result["code"] in DOCUMENT_CODES
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == set(DOCUMENT_CODES)
    assert result["text_stats"]["field_count"] >= 1
    assert result["text_stats"]["amount_count"] >= 1


def test_predict_returns_document_display_name(model_payload):
    predictor = DocumentPredictor(model_payload)
    result = predictor.predict_record({"text": SAMPLE_EXCERPT})
    assert result["document"] == predictor.documents[result["code"]]


def test_predict_batch_preserves_order(model_payload):
    predictor = DocumentPredictor(model_payload)
    texts = [
        "Receipt R-5521 from Corner Market totals $27.43, paid by card on 2026-11-02. "
        "Items purchased: office supplies and shipping supplies.",
        "Purchase order PO-1044 to Northstar Logistics for $8,300.00 of equipment. "
        "Delivery is expected before 2026-12-01.",
        "Statement ACCT-99214 shows a balance due of $1,842.30 and credit limit $5,000.00.",
    ]
    results = predictor.predict_records([{"text": text} for text in texts])
    assert len(results) == len(texts)
    assert all(0.0 <= result["confidence"] <= 1.0 for result in results)


def test_predict_empty_batch_returns_empty(model_payload):
    assert DocumentPredictor(model_payload).predict_records([]) == []


def test_info_exposes_model_metadata(model_payload):
    info = DocumentPredictor(model_payload).info()
    assert info["best_model"] == "logistic_regression"
    assert info["documents"]["invoice"] == "Invoice"
    assert info["metrics"]["accuracy"] > 0
    assert info["examples"]


def test_load_predictor_reads_artifact(model_path):
    predictor = load_predictor(model_path)
    assert predictor.best_model == "logistic_regression"
    result = predictor.predict_record({"text": SAMPLE_EXCERPT})
    assert result["code"] in DOCUMENT_CODES


def test_missing_artifact_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_predictor(tmp_path / "absent.joblib")
