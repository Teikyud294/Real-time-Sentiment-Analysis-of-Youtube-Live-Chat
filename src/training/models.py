"""Khởi tạo classifier từ cấu hình training."""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


def build_model(name: str, config: dict[str, Any], variant: str = "none", overrides: dict[str, Any] | None = None) -> Any:
    """Tạo một classifier; chỉ áp class weight cho thuật toán hỗ trợ."""
    params = dict(config["models"][name])
    params.update(overrides or {})
    if variant == "balanced" and name in {"lr", "rf"}:
        params["class_weight"] = "balanced"
    if name == "dummy":
        return DummyClassifier(**params, random_state=config["dataset"]["seed"])
    if name == "lr":
        return LogisticRegression(**params, random_state=config["dataset"]["seed"], n_jobs=1)
    if name == "nb":
        return MultinomialNB(**params)
    if name == "rf":
        params["n_jobs"] = 1
        return RandomForestClassifier(**params, random_state=config["dataset"]["seed"])
    raise ValueError(f"Model không được hỗ trợ: {name}")
