"""Tiện ích inference cho kiểm thử hợp đồng artifact đã xuất."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import joblib

LABEL_NAMES = {0: "positive", 1: "negative", 2: "neutral"}


def load_artifact(path: Path) -> Any:
    """Nạp artifact scikit-learn do chính project tạo."""
    return joblib.load(path)


def predict_batch(model: Any, clean_messages: Iterable[str]) -> list[dict[str, Any]]:
    """Trả output contract đã thống nhất cho một batch clean_message."""
    texts = list(clean_messages)
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("Mỗi clean_message phải là chuỗi")
    if not texts:
        return []
    probabilities = model.predict_proba(texts)
    classes = {int(label): index for index, label in enumerate(model.classes_)}
    outputs = []
    for row in probabilities:
        label = int(model.classes_[int(row.argmax())])
        mapped = {name: float(row[classes[index]]) if index in classes else 0.0 for index, name in LABEL_NAMES.items()}
        outputs.append({"label": label, "sentiment": LABEL_NAMES[label], "confidence": float(row.max()), "probabilities": mapped})
    return outputs
