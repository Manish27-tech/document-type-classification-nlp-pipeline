# Document Type Classification NLP Pipeline

An end-to-end, CPU-friendly NLP pipeline that classifies business document excerpts into **six document types**: Invoice, Receipt, Purchase Order, Contract, Statement and Report. It combines word TF-IDF with document signals (fields, monetary amounts, dates and identifiers), compares four classifiers under stratified cross-validation, evaluates once on a holdout split, explains predictions with permutation importance and word-level evidence, and ships with a FastAPI service, browser UI, tests, CI and documentation.

This is a new portfolio project distinct from my earlier NLP work on news topics, movie sentiment, support intents, phishing email, toxic comments, language identification, resume role classification, medical specialty routing and legal contract clause classification. Here the task is **multi-class business document type classification** from document text plus structural signals.

> **Synthetic benchmark.** Document excerpts are generated from document-type-specific templates with controlled label noise. Metrics validate pipeline mechanics, leakage control and reproducibility. They do not measure document-processing accuracy in production and must not be used to automate document handling without human review.

## Highlights

- Six-class document classification: `invoice`, `receipt`, `purchase_order`, `contract`, `statement`, `report`
- Word TF-IDF (1–2 grams, sublinear) plus six document signals: word count, sentence count, field count, amount count, date count and identifier count
- Logistic regression, calibrated linear SVM, SGD log-loss and multinomial Naive Bayes
- 3-fold stratified CV scored on accuracy, balanced accuracy, macro/weighted F1, ROC AUC OVR and log loss
- Holdout evaluation with a 6×6 confusion matrix and per-document-type quality chart
- Permutation importance by input and by group (`content`, `structure`, `financial`)
- Per-prediction word cues with supports/opposes direction, document flags and confidence bands
- FastAPI JSON API, batch endpoint and dependency-free browser UI ("Document / Compass")
- Deterministic dataset builder, committed model artifact, 65 pytest tests and GitHub Actions CI
- MIT licensed

## Results (synthetic holdout, 600 document excerpts)

Model selection uses mean cross-validated macro F1. `logistic_regression` was selected as the first entry in the registry and offered strong calibration and direct word-level interpretability.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9700 |
| Balanced accuracy | 0.9701 |
| Macro F1 | 0.9699 |
| Weighted F1 | 0.9701 |
| ROC AUC (OVR) | 0.9785 |
| Log loss | 0.2105 |

Cross-validation (3 folds, mean scores):

| Model | Accuracy | Macro F1 | ROC AUC | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9721 | 0.9721 | 0.9828 | 0.1970 |
| Linear SVM (calibrated) | 0.9721 | 0.9721 | 0.9826 | 0.1802 |
| SGD log-loss | 0.9671 | 0.9671 | 0.9830 | 0.4833 |
| Multinomial NB (text only) | 0.9721 | 0.9721 | 0.9844 | 0.7364 |

## Dataset

Rebuild the committed CSV deterministically:

```bash
python scripts/build_dataset.py
```

- 2,400 document excerpts: 1,920 train / 480 test
- 320 train + 80 test excerpts generated per document type before label noise
- Document-type-specific sentence banks with vendor, amount, date, account and reference slots
- Three to four sentences per excerpt with optional shared drafting tails
- 3% random label flips to another supported document type
- Final shuffle with stable `D00000`-style document IDs

Columns: `doc_id`, `text`, `word_count`, `sentence_count`, `field_count`, `amount_count`, `date_count`, `identifier_count`, `document`, `split`.

Only the training split is used for cross-validation and model selection. The holdout split is scored once with the selected estimator.

## Pipeline

1. **Generate** a balanced, deterministic document excerpt stream (`src/generator.py`).
2. **Validate** schema, supported document codes, split integrity, document-type coverage, feature completeness and non-empty text (`src/data.py`).
3. **Preprocess** text with word TF-IDF and median-impute, standardize numeric document signals (`src/features.py`).
4. **Compare** four classifiers with 3-fold stratified CV (`src/models.py`).
5. **Select** the best mean macro F1 and refit on the full training split.
6. **Evaluate** once on holdout; export metrics, confusion matrix, per-class chart, CV comparison and corpus chart (`src/evaluate.py`).
7. **Explain** with permutation importance and linear word-level cues (`src/explain.py`).
8. **Serve** the artifact with FastAPI and the browser UI (`src/api.py`, `web/`).

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the app:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The committed `artifacts/model.joblib` and `artifacts/metadata.json` let the API start without retraining.

CLI examples:

```bash
python scripts/predict_example.py
python scripts/predict_example.py --file examples/receipt_example.json
python -m src predict --text "Invoice INV-8842 issued to Acme Corp with a total of $1,250.00 due by 2026-11-03."
python -m src info
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and model name |
| `GET` | `/api/documents` | Supported document codes and names |
| `GET` | `/api/examples` | One reference holdout excerpt per document type |
| `GET` | `/api/model` | Metadata, metrics, importances and examples |
| `POST` | `/api/predict` | Classify one document excerpt |
| `POST` | `/api/predict/batch` | Classify 1–16 document excerpts |
| `GET` | `/` | Browser interface |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Invoice INV-8842 issued to Acme Corp with a total of $1,250.00 due by 2026-11-03."}'
```

Response (abridged):

```json
{
  "code": "invoice",
  "document": "Invoice",
  "confidence": 0.99,
  "confidence_band": "very high",
  "probabilities": {"invoice": 0.99},
  "profile_flags": ["multiple document fields", "document identifiers present"],
  "text_stats": {"word_count": 35, "sentence_count": 2, "field_count": 5, "amount_count": 1, "date_count": 1, "identifier_count": 1},
  "top_drivers": [{"feature": "text", "group": "content", "importance": 0.7}],
  "top_tokens": [{"token": "invoice", "weight": 0.4, "direction": "supports"}]
}
```

The live model returns the full probability distribution and evidence lists.

## Project Structure

```text
.
├── .github/workflows/ci.yml    # lint, dataset rebuild, tests, train, readiness
├── artifacts/                  # committed model.joblib + metadata.json
├── data/documents.csv          # committed synthetic dataset
├── docs/                       # architecture, model card, data card, API guide
├── examples/                   # Invoice, Receipt and Purchase Order payloads
├── reports/                    # metrics, JSON summaries and generated figures
├── scripts/                    # dataset build, readiness, example scoring
├── src/                        # config, generator, features, models, train, API
├── tests/                      # 65-test pytest suite
├── web/                        # browser interface
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Docker

```bash
docker build -t document-compass .
docker run --rm -p 8000:8000 document-compass
```

The image rebuilds the dataset, trains the reference pipeline and serves the API with a health check.

## Engineering Notes

- **Determinism:** fixed seed, fixed split, fixed random states for CV, estimators and permutation importance.
- **Leakage control:** TF-IDF, imputer and scaler live inside the scikit-learn pipeline and are fitted inside each CV fold.
- **Model selection:** cross-validated macro F1; ROC AUC and log loss are reported as secondary checks. Holdout is untouched until final evaluation.
- **Serialization:** one joblib payload stores the model, document registry, metrics, importances, confidence bands and UI examples.
- **Tests:** 65 tests cover configuration, generator determinism, validation, features, model registry, metrics, explanations, inference, API contracts and training orchestration.
- **Lint and CI:** ruff (`E`, `F`, `I`, `B`) and GitHub Actions on Python 3.11.
- **Offline:** no network or external corpus is required.

## Limitations

- Template-generated excerpts are repetitive and far cleaner than real documents with tables, stamps, handwritten notes and multi-page layouts.
- Document labels are mutually exclusive; real excerpts often combine types (e.g. an invoice with contract terms).
- Document vocabulary is strongly type-specific, so results overstate separability compared with real documents.
- Random uniform label noise does not represent ambiguous documents.
- Numeric signals carry limited independent signal because the synthetic text already encodes the document type.
- Six document types only; no OCR, PDF parsing, table extraction or handwriting recognition.
- **Not for automated document processing without human review.** A predicted document type is not professional advice.

## Ethical Use

Document classification can affect commercial records and obligations. This project is a synthetic benchmark and portfolio demonstration only. It has not been validated for production document processing, accuracy, fairness or compliance requirements. Any real-world deployment would require human oversight, representative licensed data, privacy and security controls, bias audits and legal review.

## License

MIT. See [LICENSE](LICENSE).
