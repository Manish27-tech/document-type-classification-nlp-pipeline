"""Permutation importance, review flags and word cues."""

from __future__ import annotations

from src.data import split_features_target
from src.explain import (
    document_cues,
    permutation_importance_table,
    save_feature_importance,
    save_group_importance,
)


def test_permutation_importance_covers_every_column(sample_frame, fitted_model):
    test = sample_frame[sample_frame["split"] == "test"]
    features, target = split_features_target(test)
    groups, rows = permutation_importance_table(
        fitted_model, features, target, n_repeats=1, random_state=0
    )
    assert {row["feature"] for row in rows} == set(features.columns)
    assert {group["group"] for group in groups} == {"content", "structure", "financial"}
    assert abs(sum(group["share"] for group in groups) - 1.0) < 0.01


def test_document_cues_return_weighted_words(sample_frame, fitted_model):
    test = sample_frame[sample_frame["split"] == "test"].reset_index(drop=True)
    features, _ = split_features_target(test)
    text = str(test.loc[0, "text"])
    cues = document_cues(fitted_model, features.iloc[[0]], text, top_n=6)
    assert 0 < len(cues) <= 6
    assert all(isinstance(cue["token"], str) and cue["token"] for cue in cues)
    assert all(cue["direction"] in {"supports", "opposes"} for cue in cues)
    assert all(
        (cue["direction"] == "supports") == (cue["weight"] >= 0) for cue in cues
    )
    assert [abs(cue["weight"]) for cue in cues] == sorted(
        (abs(cue["weight"]) for cue in cues), reverse=True
    )


def test_feature_importance_artifact_is_written(tmp_path):
    rows = [
        {"feature": "text", "group": "content", "importance": 0.7},
        {"feature": "field_count", "group": "financial", "importance": 0.1},
    ]
    path = save_feature_importance(rows, tmp_path / "importance.csv")
    assert path.exists()
    assert "text" in path.read_text(encoding="utf-8")


def test_group_importance_artifact_is_written(tmp_path):
    groups = [
        {"group": "content", "importance": 0.7, "share": 0.8},
        {"group": "structure", "importance": 0.1, "share": 0.15},
        {"group": "financial", "importance": 0.05, "share": 0.05},
    ]
    path = save_group_importance(groups, tmp_path / "groups.png")
    assert path.exists() and path.stat().st_size > 0
