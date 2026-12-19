"""Project paths and document-type classification settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "documents.csv"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3

TARGET = "document"
TEXT_COLUMN = "text"
DOCUMENTS = {
    "invoice": "Invoice",
    "receipt": "Receipt",
    "purchase_order": "Purchase Order",
    "contract": "Contract",
    "statement": "Statement",
    "report": "Report",
}
DOCUMENT_CODES = list(DOCUMENTS)

STAT_FEATURES = [
    "word_count",
    "sentence_count",
    "field_count",
    "amount_count",
    "date_count",
    "identifier_count",
]
FEATURE_NAMES = [TEXT_COLUMN] + STAT_FEATURES
FEATURE_GROUPS = {
    "content": [TEXT_COLUMN],
    "structure": ["word_count", "sentence_count", "identifier_count"],
    "financial": ["field_count", "amount_count", "date_count"],
}

CONFIDENCE_BANDS = (
    (0.50, "low"),
    (0.70, "moderate"),
    (0.90, "high"),
    (1.01, "very high"),
)
