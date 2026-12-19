"""Configuration invariants."""

from __future__ import annotations

from src.config import (
    DOCUMENT_CODES,
    DOCUMENTS,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    STAT_FEATURES,
    TARGET,
    TEXT_COLUMN,
)


def test_feature_names_are_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_target_and_text_columns():
    assert TARGET == "document"
    assert TEXT_COLUMN == "text"
    assert TEXT_COLUMN in FEATURE_NAMES
    assert TARGET not in FEATURE_NAMES


def test_feature_groups_cover_every_input():
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert set(grouped) == set(FEATURE_NAMES)
    assert len(grouped) == len(set(grouped))


def test_document_registry_is_complete():
    assert len(DOCUMENT_CODES) == 6
    assert set(DOCUMENTS) == set(DOCUMENT_CODES)
    assert DOCUMENTS["invoice"] == "Invoice"
    assert DOCUMENTS["report"] == "Report"


def test_stat_features_are_numeric_side_features():
    assert len(STAT_FEATURES) == 6
    assert set(STAT_FEATURES).isdisjoint({TEXT_COLUMN, TARGET})
