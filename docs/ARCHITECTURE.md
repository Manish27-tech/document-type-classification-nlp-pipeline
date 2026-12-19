# Architecture

## Flow

```text
scripts/build_dataset.py
        │
        ▼
data/contracts.csv ──► src/data.py ──► train / test split
                                            │        │
                                            │        └── holdout (used once)
                                            ▼
                                     src/features.py
                       word TF-IDF + 6 contract-document signals
                                            │
                                            ▼
                                      src/models.py
                       CV over 4 classifiers, select by macro F1
                                            │
                                            ▼
                                      src/train.py
                 final fit ──► evaluation ──► importance ──► artifacts
                                            │
                       ┌────────────────────┼────────────────────┐
                       ▼                    ▼                    ▼
                 joblib payload       JSON reports        PNG figures
                       │
                       ▼
                 src/predict.py ──► src/api.py ──► web/
```

## Modules

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Paths, seed, document registry, schema, feature groups, confidence bands |
| `src/text.py` | Contract-document statistics, drafting profile flags and confidence banding |
| `src/generator.py` | Deterministic document-specific synthetic contract corpus with label noise |
| `src/data.py` | CSV loading, validation and dataset summaries |
| `src/features.py` | Word TF-IDF pipeline and numeric preprocessing |
| `src/models.py` | Candidate estimators, CV scoring and model selection |
| `src/evaluate.py` | Multiclass metrics and report figures |
| `src/explain.py` | Permutation importance and word-level evidence |
| `src/train.py` | Orchestration, artifact and report export |
| `src/predict.py` | Artifact loading and inference |
| `src/schemas.py` | Pydantic request/response contracts |
| `src/api.py` | FastAPI routes and static UI mount |
| `src/__main__.py` | CLI: `info`, `predict`, `serve` |

## Data contract

Rows must contain `text`, six contract-document features, a supported `document` code and `split ∈ {train, test}`. Loading fails on missing columns, unknown splits, unsupported codes, missing feature values, blank documents or a split that lacks any document type. No preprocessing state is learned before the train/test split.

## Feature design

- **Content block:** word TF-IDF, 1–2 grams, lowercase, unicode accent stripping, sublinear TF, up to 6,000 features. Captures document-specific legal vocabulary and drafting phrases.
- **Drafting block:** `word_count`, `sentence_count`, `identifier_count`. Median-imputed and standardized inside the pipeline.
- **Legal block:** `field_count`, `amount_count`, `date_count`. Median-imputed and standardized.
- **Text-only baseline:** multinomial Naive Bayes uses word TF-IDF only, because its likelihood model expects non-negative features.

Word n-grams carry most of the synthetic signal because the generator assigns distinct document vocabularies to each class. Numeric blocks also reflect document-specific drafting patterns, such as quoted defined terms in confidentiality documents, dollar amounts in payment terms and section references in termination provisions.

## Model selection

Stratified 3-fold CV on the training split, shared folds, six scoring functions. Selection is by mean macro F1 because all six document types matter equally and support is roughly balanced. ROC AUC OVR and log loss act as secondary checks.

The holdout split is scored once after selection. Metrics, confusion matrix, importances and evidence come from that single pass.

## Inference contract

`DocumentPredictor` recomputes contract statistics from raw text, assembles the model frame, runs `predict_proba`, and returns the full probability distribution sorted descending, plus confidence band, drafting flags and weighted word evidence for the winning document. Positive token weights support the predicted document; negative weights oppose it.

## Failure behaviour

- Missing artifact: startup returns an app whose `/api/health` responds `503` with a training hint.
- Empty, missing or oversized text: rejected by Pydantic (`422`).
- Batch size outside 1–16: rejected by Pydantic (`422`).
- Missing model file: `FileNotFoundError` with the expected path.

## Determinism

Generator, split, CV folds, estimators and permutation importance use seed `42`. Rebuilding and retraining reproduces the committed metrics on the same scikit-learn major version. CI retrains from scratch to catch drift.
