# API Guide

Base URL: `http://127.0.0.1:8000`

Interactive docs: `/docs` (Swagger UI) and `/redoc`.

## Health

```http
GET /api/health
```

```json
{"status": "ok", "model": "logistic_regression"}
```

Returns `503` when the service started without a trained artifact.

## Documents

```http
GET /api/documents
```

```json
{"documents": {"confidentiality": "Confidentiality", "termination": "Termination", "indemnification": "Indemnification", "governing_law": "Governing Law", "payment_terms": "Payment Terms", "limitation_of_liability": "Limitation of Liability"}}
```

## Model metadata

```http
GET /api/model
```

Returns the selected model, holdout metrics, feature and group importance, reference examples, document registry and training timestamp.

## Examples

```http
GET /api/examples
```

Returns one holdout contract document per document type with observed label, predicted document, probability, confidence band, drafting flags, word cues and profile summary.

## Classify one contract document

```http
POST /api/predict
Content-Type: application/json
```

```json
{"text": "Section 4. The Receiving Party shall keep the \"Confidential Information\" of the other party confidential and must not disclose it to any third party without prior written consent."}
```

Validation: `text` is required, 1–12,000 characters.

Response fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `code` | string | winning document code |
| `document` | string | winning document display name |
| `confidence` | float | probability of the winning document |
| `confidence_band` | string | low / moderate / high / very high |
| `probabilities` | object | all six codes, sorted descending |
| `profile_flags` | string[] | defined terms, obligations, payment amounts, cross-references, length signals |
| `text_stats` | object | words, sentences, defined terms, obligations, payment amounts, cross-references |
| `top_drivers` | object[] | strongest global features from permutation importance |
| `top_tokens` | object[] | weighted word n-grams supporting or opposing the predicted document |

Example (abridged):

```json
{
  "code": "confidentiality",
  "document": "Confidentiality",
  "confidence": 0.98,
  "confidence_band": "very high",
  "probabilities": {"confidentiality": 0.98, "termination": 0.008},
  "profile_flags": ["multiple defined terms", "dense obligation language"],
  "text_stats": {"word_count": 48, "sentence_count": 3, "field_count": 3, "amount_count": 4, "date_count": 0, "identifier_count": 1},
  "top_drivers": [{"feature": "text", "group": "content", "importance": 0.7}],
  "top_tokens": [{"token": "confidential", "weight": 0.4, "direction": "supports"}]
}
```

## Classify a batch

```http
POST /api/predict/batch
Content-Type: application/json
```

```json
{
  "texts": [
    {"text": "The Company shall pay each undisputed invoice within thirty days of receipt."},
    {"text": "Either party may terminate this Agreement upon thirty days' prior written notice."}
  ]
}
```

Accepts 1–16 contract documents and returns `{"predictions": [...]}` in request order.

## Errors

| Status | Cause |
| --- | --- |
| `422` | Missing/blank text, text over 12,000 characters, empty or oversized batch |
| `503` | Model artifact missing at startup |
| `500` | Unexpected inference failure |

## CLI equivalents

```bash
python -m src info
python -m src predict --text "The Supplier shall indemnify the Company against third-party claims."
python -m src predict --file examples/confidentiality_document.json
python -m src serve --port 8000
```

## Client example

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/api/predict",
    json={"text": "The Company shall pay each undisputed invoice within thirty days of receipt."},
    timeout=10,
)
response.raise_for_status()
print(response.json()["document"], response.json()["confidence"])
```
