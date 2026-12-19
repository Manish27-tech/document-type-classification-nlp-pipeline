"""Multiclass evaluation metrics and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

from .config import DOCUMENT_CODES, DOCUMENTS


def evaluate_model(model, features, target, labels: list[str] | None = None) -> dict:
    labels = labels or DOCUMENT_CODES
    probabilities = model.predict_proba(features)
    predicted = model.classes_[np.argmax(probabilities, axis=1)]
    matrix = confusion_matrix(target, predicted, labels=labels)
    report = classification_report(
        target, predicted, labels=labels, output_dict=True, zero_division=0
    )
    per_class = [
        {
            "code": code,
            "name": DOCUMENTS[code],
            "precision": round(float(report[code]["precision"]), 4),
            "recall": round(float(report[code]["recall"]), 4),
            "f1": round(float(report[code]["f1-score"]), 4),
            "support": int(report[code]["support"]),
        }
        for code in labels
    ]
    confusions = [
        {
            "observed": labels[row],
            "predicted": labels[column],
            "count": int(matrix[row, column]),
        }
        for row in range(len(labels))
        for column in range(len(labels))
        if row != column and matrix[row, column] > 0
    ]
    confusions.sort(key=lambda item: item["count"], reverse=True)
    return {
        "accuracy": round(float(accuracy_score(target, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(target, predicted)), 4),
        "macro_f1": round(float(f1_score(target, predicted, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(target, predicted, average="weighted", zero_division=0)), 4
        ),
        "roc_auc": round(
            float(
                roc_auc_score(
                    target, probabilities, multi_class="ovr", labels=sorted(labels)
                )
            ),
            4,
        ),
        "log_loss": round(float(log_loss(target, probabilities, labels=sorted(labels))), 4),
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
        "per_class": per_class,
        "top_confusions": confusions[:5],
    }


def save_confusion_matrix(matrix: list[list[int]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    image = ax.imshow(values, cmap="YlGnBu")
    names = [DOCUMENTS[code] for code in DOCUMENT_CODES]
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted document")
    ax.set_ylabel("Observed document")
    ax.set_title("Holdout contract document classification confusion matrix")
    threshold = values.max() / 2 if values.max() else 0
    for row in range(len(names)):
        for column in range(len(names)):
            color = "white" if values[row, column] > threshold else "#1e2a32"
            ax.text(column, row, str(values[row, column]), ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_class_metrics(per_class: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(per_class)
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    positions = np.arange(len(frame))
    for offset, metric, color in [
        (-0.24, "precision", "#22577a"),
        (0.0, "recall", "#38a3a5"),
        (0.24, "f1", "#c7a44a"),
    ]:
        ax.bar(positions + offset, frame[metric], width=0.24, label=metric.title(), color=color)
    ax.set_xticks(positions, frame["name"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-contract document classification quality")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_cv_comparison(scores: dict, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for offset, metric, color in [
        (-0.19, "macro_f1", "#22577a"),
        (0.19, "roc_auc", "#38a3a5"),
    ]:
        values = [scores[name][metric] for name in names]
        bars = ax.bar(
            positions + offset,
            values,
            width=0.36,
            label=metric.replace("_", " ").upper(),
            color=color,
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xticks(positions, [name.replace("_", " ").title() for name in names])
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Cross-validation score")
    ax.set_title("Contract document model comparison")
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_document_support(summary: dict, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = summary["documents"]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    positions = np.arange(len(rows))
    ax.bar(positions, [row["train_rows"] for row in rows], color="#22577a", label="train")
    ax.bar(
        positions,
        [row["test_rows"] for row in rows],
        bottom=[row["train_rows"] for row in rows],
        color="#9ad1c7",
        label="test",
    )
    ax.set_xticks(positions, [row["name"] for row in rows], rotation=15)
    ax.set_ylabel("Contract documents")
    ax.set_title("Balanced synthetic document corpus")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
