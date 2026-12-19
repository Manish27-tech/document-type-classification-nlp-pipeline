"""Document statistics, drafting flags and confidence bands."""

from __future__ import annotations

from src.config import CONFIDENCE_BANDS
from src.text import compute_document_stats, confidence_band, profile_flags


def test_stats_count_words_sentences_and_fields():
    stats = compute_document_stats(
        "Invoice INV-8842 issued to Acme Corp with a total of $1,250.00 due by 2026-11-03."
    )
    assert stats["word_count"] >= 12
    assert stats["sentence_count"] == 2
    assert stats["field_count"] >= 1
    assert stats["amount_count"] == 1
    assert stats["date_count"] == 1
    assert stats["identifier_count"] >= 1


def test_stats_count_amounts_dates_and_identifiers():
    stats = compute_document_stats(
        "Receipt R-5521 on 11/14/2026 totaling $27.43 and $5.99, paid November 18, 2026. PO-1044 referenced."
    )
    assert stats["amount_count"] >= 2
    assert stats["date_count"] == 2
    assert stats["identifier_count"] >= 2


def test_missing_document_markers_default_to_zero():
    stats = compute_document_stats("This is just a general business note without structure.")
    assert stats["field_count"] == 0
    assert stats["amount_count"] == 0
    assert stats["date_count"] == 0
    assert stats["identifier_count"] == 0


def test_profile_flags_describe_document_shape():
    flags = profile_flags(
        "Invoice INV-8842 and INV-9011 for Acme Corp totaling $1,250.00 and $4,875.50 "
        "due by 2026-11-03 and 2026-12-01. Payment terms net thirty."
    )
    assert "multiple monetary amounts" in flags
    assert "multiple monetary amounts" in flags
    assert "multiple dates referenced" in flags
    assert "document identifiers present" in flags


def test_profile_flags_warn_about_short_excerpt():
    assert "short document excerpt" in profile_flags("Please pay the invoice.")


def test_confidence_bands_map_boundaries():
    assert confidence_band(0.49, CONFIDENCE_BANDS) == "low"
    assert confidence_band(0.50, CONFIDENCE_BANDS) == "moderate"
    assert confidence_band(0.70, CONFIDENCE_BANDS) == "high"
    assert confidence_band(0.90, CONFIDENCE_BANDS) == "very high"
