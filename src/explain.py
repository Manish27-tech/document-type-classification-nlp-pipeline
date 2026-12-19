"""Permutation importance, document flags and word-level cues."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import DOCUMENTS, FEATURE_GROUPS

GROUP_ORDER = ["content", "structure", "financial"]
COLORS = ["#22577a", "#38a3a5", "#c7a44a"]


def permutation_importance_table(
    model,
    features,
    target,
    n_repeats: int = 4,
    random_state: int = 42,
) -> tuple[list[dict], list[dict]]:
    result = permutation_importance(
        model,
        features,
        target,
        scoring="f1_macro",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    group_of = {
        feature: group
        for group, group_features in FEATURE_GROUPS.items()
        for feature in group_features
    }
    rows = [
        {
            "feature": feature,
            "group": group_of.get(feature, "other"),
            "importance": round(float(importance), 4),
        }
        for feature, importance in zip(features.columns, result.importances_mean, strict=True)
    ]
    rows.sort(key=lambda row: row["importance"], reverse=True)
    totals = {group: 0.0 for group in FEATURE_GROUPS}
    for row in rows:
        totals[row["group"]] += max(row["importance"], 0.0)
    total = sum(totals.values()) or 1.0
    groups = [
        {"group": group, "importance": round(value, 4), "share": round(value / total, 4)}
        for group, value in totals.items()
    ]
    groups.sort(key=lambda row: row["importance"], reverse=True)
    return groups, rows


def _classifier_and_vectorizer(model):
    preprocess = model.named_steps.get("preprocess")
    classifier = model.named_steps["clf"]
    vectorizer = preprocess.named_transformers_["word"] if preprocess is not None else None
    return classifier, vectorizer


def _coefficients(classifier):
    weights = getattr(classifier, "coef_", None)
    if weights is None and hasattr(classifier, "calibrated_classifiers_"):
        estimator = getattr(classifier.calibrated_classifiers_[0], "estimator", None)
        weights = getattr(estimator, "coef_", None)
    if weights is None and hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_ - classifier.feature_log_prob_.mean(axis=0)
    return weights


def document_cues(model, features, text: str, top_n: int = 8) -> list[dict]:
    classifier, vectorizer = _classifier_and_vectorizer(model)
    weights = _coefficients(classifier)
    if weights is None or vectorizer is None:
        return []
    names = vectorizer.get_feature_names_out()
    predicted = str(model.predict(features)[0])
    class_index = list(model.classes_).index(predicted)
    matrix = vectorizer.transform([text]).tocoo()
    cues = []
    for column, value in zip(matrix.col, matrix.data, strict=True):
        weight = round(float(value * weights[class_index][column]), 4)
        cues.append(
            {
                "token": str(names[column]),
                "weight": weight,
                "direction": "supports" if weight >= 0 else "opposes",
            }
        )
    cues.sort(key=lambda item: abs(item["weight"]), reverse=True)
    return cues[:top_n]


def save_feature_importance(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(groups, key=lambda row: GROUP_ORDER.index(row["group"]))
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    bars = ax.barh(
        [row["group"].replace("_", " ").title() for row in ordered][::-1],
        [row["share"] for row in ordered][::-1],
        color=[COLORS[GROUP_ORDER.index(row["group"])] for row in ordered][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of positive permutation importance")
    ax.set_title("Contract content vs legal signals")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


__all__ = [
    "DOCUMENTS",
    "permutation_importance_table",
    "save_feature_importance",
    "save_group_importance",
    "document_cues",
]
