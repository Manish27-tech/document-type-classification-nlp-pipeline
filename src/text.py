"""Document-document statistics and drafting flags shared by data and inference."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z0-9$%.,'-]+")
SENTENCE_RE = re.compile(r"[.!?]+")
AMOUNT_RE = re.compile(r"\$\s?[\d,]+(?:\.\d{1,2})?")
DATE_RE = re.compile(
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b",
    re.IGNORECASE,
)
IDENTIFIER_RE = re.compile(
    r"\b(?:INV|PO|P[-O]?O|#?)\s?\d{3,}\b"
    r"|\b(?:invoice|receipt|purchase order|PO|account|statement)\s?(?:#|no\.?|number)?\s?\d{3,}\b",
    re.IGNORECASE,
)
FIELD_RE = re.compile(
    r"\b(?:invoice\s?(?:#|no\.?|number)|bill\s?to|ship\s?to|total|due\s?date|payment\s?terms|"
    r"purchase\s?order|PO\s?number|vendor|account\s?number|balance\s?due|minimum\s?payment|"
    r"statement\s?date|effective\s?date|governing\s?law|executive\s?summary|credit\s?limit)\b",
    re.IGNORECASE,
)


def compute_document_stats(text: str) -> dict:
    return {
        "word_count": len(WORD_RE.findall(text)),
        "sentence_count": len([part for part in SENTENCE_RE.split(text) if part.strip()]),
        "field_count": len(FIELD_RE.findall(text)),
        "amount_count": len(AMOUNT_RE.findall(text)),
        "date_count": len(DATE_RE.findall(text)),
        "identifier_count": len(IDENTIFIER_RE.findall(text)),
    }


def profile_flags(text: str) -> list[str]:
    stats = compute_document_stats(text)
    flags = []
    if stats["field_count"] >= 3:
        flags.append("multiple document fields")
    if stats["amount_count"] >= 2:
        flags.append("multiple monetary amounts")
    if stats["date_count"] >= 2:
        flags.append("multiple dates referenced")
    if stats["identifier_count"] >= 2:
        flags.append("document identifiers present")
    if stats["word_count"] < 45:
        flags.append("short document excerpt")
    if stats["word_count"] > 120:
        flags.append("long document excerpt")
    return flags


def confidence_band(confidence: float, bands) -> str:
    for threshold, label in bands:
        if confidence < threshold:
            return label
    return bands[-1][1]
