"""Métriques de classification utilisées par les pipelines du projet."""

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_score) -> dict:
    """Calcule les métriques principales vues dans le corpus Jedha."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    false_negative_rate = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "false_negative_rate": false_negative_rate,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def threshold_table(y_true, y_score, thresholds: Iterable[float]) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        pred = (np.asarray(y_score) >= threshold).astype(int)
        metrics = classification_metrics(y_true, pred, y_score)
        rows.append({"threshold": float(threshold), **metrics})
    return pd.DataFrame(rows)


def select_operational_threshold(table: pd.DataFrame, target_recall: float) -> pd.Series:
    """Privilégie le rappel, puis maximise le F1 parmi les seuils admissibles."""
    eligible = table[table["recall"] >= target_recall]
    if not eligible.empty:
        return eligible.sort_values(["f1", "precision"], ascending=False).iloc[0]
    return table.sort_values(["recall", "f1"], ascending=False).iloc[0]
