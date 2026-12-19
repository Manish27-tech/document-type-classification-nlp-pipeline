"""FastAPI contract document classification endpoints."""

from __future__ import annotations

from src.config import DOCUMENT_CODES

EXCERPT_TEXT = (
    "Invoice INV-8842 issued to Acme Corp with a total of $1,250.00 due by 2026-11-03. "
    "Line items include consulting services, licensing fees and applicable taxes."
)


def test_health_reports_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "logistic_regression"


def test_documents_endpoint_lists_six_documents(client):
    payload = client.get("/api/documents").json()
    assert len(payload["documents"]) == 6
    assert payload["documents"]["invoice"] == "Invoice"


def test_model_endpoint_returns_metadata(client):
    payload = client.get("/api/model").json()
    for key in (
        "best_model",
        "metrics",
        "group_importance",
        "feature_importance",
        "examples",
        "documents",
    ):
        assert key in payload
    assert payload["metrics"]["accuracy"] > 0


def test_examples_endpoint_returns_reference_contracts(client):
    payload = client.get("/api/examples").json()
    assert len(payload["examples"]) >= 3
    assert all("profile" in example for example in payload["examples"])


def test_predict_endpoint_returns_document(client):
    response = client.post("/api/predict", json={"text": EXCERPT_TEXT})
    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] in DOCUMENT_CODES
    assert payload["document"]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["probabilities"], dict)
    assert isinstance(payload["profile_flags"], list)
    assert isinstance(payload["top_tokens"], list)
    assert payload["text_stats"]["word_count"] > 0


def test_batch_endpoint_scores_multiple_contracts(client):
    response = client.post(
        "/api/predict/batch",
        json={
            "texts": [
                {"text": "Receipt R-5521 from Corner Market totals $27.43, paid by card on 2026-11-02."},
                {"text": "Statement ACCT-99214 shows a balance due of $1,842.30 with minimum payment $415.00."},
            ]
        },
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_predict_rejects_blank_text(client):
    assert client.post("/api/predict", json={"text": ""}).status_code == 422


def test_predict_rejects_missing_text(client):
    assert client.post("/api/predict", json={}).status_code == 422


def test_batch_rejects_empty_list(client):
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422


def test_index_serves_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Document / Compass" in response.text
