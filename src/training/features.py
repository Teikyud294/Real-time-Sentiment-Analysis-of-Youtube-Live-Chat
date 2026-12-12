"""Trích xuất đặc trưng văn bản thưa cho pipeline học máy."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline


def build_features(name: str, config: dict[str, Any]) -> FeatureUnion | TfidfVectorizer:
    """Tạo vectorizer word, char hoặc hybrid theo cấu hình tập trung."""
    def vectorizer(analyzer: str) -> TfidfVectorizer:
        """Tạo TF-IDF vectorizer sparse cho một kiểu n-gram."""
        options = dict(config[analyzer])
        configured_analyzer = options.pop("analyzer", analyzer)
        options["ngram_range"] = tuple(options["ngram_range"])
        options["dtype"] = np.float32 if options.get("dtype") == "float32" else np.float64
        return TfidfVectorizer(analyzer=configured_analyzer, **options)

    if name == "word":
        return vectorizer("word")
    if name == "char":
        return vectorizer("char")
    if name == "hybrid":
        return FeatureUnion([("word", vectorizer("word")), ("char", vectorizer("char"))])
    raise ValueError(f"Feature mode không được hỗ trợ: {name}")


def build_pipeline(feature_name: str, model: Any, config: dict[str, Any]) -> Pipeline:
    """Đóng gói vectorizer và classifier để inference dùng cùng một hợp đồng."""
    return Pipeline([("features", build_features(feature_name, config)), ("classifier", model)])
