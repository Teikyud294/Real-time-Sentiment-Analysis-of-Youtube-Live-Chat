"""Tính classification metrics thống nhất cho ba nhãn cảm xúc."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

LABELS = [0, 1, 2]
LABEL_NAMES = ["Positive", "Negative", "Neutral"]


def evaluate(y_true: Any, y_pred: Any, domains: Any | None = None) -> dict[str, Any]:
    """Trả về metrics tổng thể, per-class, confusion matrix và theo domain."""
    report = classification_report(y_true, y_pred, labels=LABELS, target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True), out=np.zeros_like(matrix, dtype=float), where=matrix.sum(axis=1, keepdims=True) != 0)
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "per_class": {name: {key: float(report[name][key]) for key in ("precision", "recall", "f1-score")} | {"support": int(report[name]["support"])} for name in LABEL_NAMES},
        "confusion_matrix": matrix.tolist(),
        "normalized_confusion_matrix": normalized.tolist(),
    }
    if domains is not None:
        domain_metrics = {}
        true_series, pred_series, domain_series = map(pd.Series, (y_true, y_pred, domains))
        for domain in sorted(domain_series.unique()):
            mask = domain_series.eq(domain).to_numpy()
            domain_metrics[str(domain)] = {
                "macro_f1": float(f1_score(true_series[mask], pred_series[mask], labels=LABELS, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(true_series[mask], pred_series[mask])),
                "support": int(mask.sum()),
            }
        result["per_domain"] = domain_metrics
    return result
