"""Évaluation simple des modèles de sentiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from utils.plots import save_confusion, save_roc


def compute_binary_metrics(
    y_true,
    probabilities,
    model_name: str,
    threshold: float = 0.5,
) -> dict:
    """Calcule les métriques principales d'une classification binaire."""
    probabilities = np.asarray(probabilities).reshape(-1)
    predictions = (probabilities >= threshold).astype(int)

    return {
        "model": model_name,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def evaluate_binary_classifier(
    y_true,
    probabilities,
    model_name: str,
    metrics_dir: Path,
    figures_dir: Path,
    threshold: float = 0.5,
) -> dict:
    """Évalue le modèle sur le test et sauvegarde métriques et graphiques."""
    probabilities = np.asarray(probabilities).reshape(-1)
    predictions = (probabilities >= threshold).astype(int)
    metrics = compute_binary_metrics(
        y_true,
        probabilities,
        model_name=model_name,
        threshold=threshold,
    )

    with (metrics_dir / f"{model_name}_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    save_confusion(
        y_true,
        predictions,
        figures_dir / f"{model_name}_confusion_matrix.png",
    )
    save_roc(
        y_true,
        probabilities,
        figures_dir / f"{model_name}_roc_curve.png",
    )
    return metrics
