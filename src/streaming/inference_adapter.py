"""Tầng Sentiment Inference dùng chung cho Spark Streaming và thử nghiệm độc lập.

Hỗ trợ hai backend:
- ``mock``: bộ suy luận giả lập bằng từ vựng cảm xúc tiếng Việt (chạy ngay không cần model TV2).
- ``joblib``: nạp trực tiếp ``model.joblib`` (pipeline scikit-learn TF-IDF + LR/MNB từ TV2).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
import pandas as pd

from configs.setting import LABEL_ID_TO_NAME, SENTIMENT_LABELS

_POSITIVE_PHRASES: tuple[str, ...] = (
    "cố lên",
    "vô địch",
    "quá hay",
    "hay quá",
    "xuất sắc",
    "tuyệt vời",
    "đỉnh quá",
    "đỉnh cao",
    "ngon quá",
    "đẹp quá",
    "dễ thương",
    "thắng rồi",
    "chiến thắng",
    "hóng quá",
    "yêu quá",
    "chúc mừng",
    "mãi đỉnh",
    "10 điểm",
    "quá đã",
)

_POSITIVE_TOKENS: frozenset[str] = frozenset({
    "hay",
    "đỉnh",
    "đẹp",
    "xinh",
    "yêu",
    "thích",
    "tuyệt",
    "ngon",
    "giỏi",
    "chất",
    "mượt",
    "tốt",
    "thắng",
    "win",
    "pro",
    "vip",
    "gg",
    "haha",
    "hihi",
    "kaka",
    "oke",
    "ok",
    "ngọt",
})

_POSITIVE_EMOJIS: tuple[str, ...] = (
    "🍀",
    "❤",
    "💗",
    "💖",
    "💛",
    "🔥",
    "👏",
    "🎉",
    "🏆",
    "🥰",
    "😍",
    "😊",
    "😁",
    "😂",
    "🤣",
    "👍",
    ":))",
    "=))",
    ":D",
    ":face-blue-smiling:",
    ":face-green-smiling:",
    ":face-red-heart-shape:",
    ":trophy-yellow-smiling:",
)

_NEGATIVE_PHRASES: tuple[str, ...] = (
    "chán quá",
    "quá tệ",
    "tệ quá",
    "dở quá",
    "thua rồi",
    "tạch rồi",
    "phá game",
    "câu giờ",
    "lâu quá",
    "lag quá",
    "ức chế",
    "thất vọng",
    "bó tay",
    "vô duyên",
    "không ổn",
    "đánh ngu",
    "đá ngu",
)

_NEGATIVE_TOKENS: frozenset[str] = frozenset({
    "chán",
    "tệ",
    "dở",
    "ngu",
    "gà",
    "ghét",
    "lag",
    "lỗi",
    "thua",
    "tạch",
    "cút",
    "bẩn",
    "rác",
    "xấu",
    "buồn",
    "khóc",
    "chửi",
    "lâu",
    "toang",
    "nát",
    "phế",
    "gãy",
    "đau",
})

_NEGATIVE_EMOJIS: tuple[str, ...] = (
    "😭",
    "😢",
    "😡",
    "🤬",
    "👎",
    "💔",
    "😒",
    "🤮",
    ":((",
    "=((",
    ":face-purple-crying:",
    ":eyes-purple-crying:",
    ":face-pink-tears:",
)

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def _normalize_label(raw_label: Any) -> str:
    if isinstance(raw_label, (int, np.integer)):
        return LABEL_ID_TO_NAME.get(int(raw_label), "neutral")
    text = str(raw_label).strip().lower()
    if text in SENTIMENT_LABELS:
        return text
    if text.isdigit():
        return LABEL_ID_TO_NAME.get(int(text), "neutral")
    return "neutral"


class SentimentPredictor(Protocol):
    model_name: str

    def predict_batch(self, texts: Sequence[Any]) -> list[tuple[str, float]]:
        ...


class MockSentimentPredictor:
    """Bộ dự đoán giả lập xác định (deterministic) dùng để test end-to-end khi chờ TV2."""

    def __init__(self, model_name: str = "mock-lexicon") -> None:
        self.model_name = model_name

    def predict_one(self, raw_text: Any) -> tuple[str, float]:
        text = _safe_text(raw_text)
        if not text:
            return "neutral", 0.50

        lower = text.casefold()
        pos_hits = sum(2 for phrase in _POSITIVE_PHRASES if phrase in lower)
        neg_hits = sum(2 for phrase in _NEGATIVE_PHRASES if phrase in lower)

        tokens = _TOKEN_RE.findall(lower)
        pos_hits += sum(1 for tok in tokens if tok in _POSITIVE_TOKENS)
        neg_hits += sum(1 for tok in tokens if tok in _NEGATIVE_TOKENS)

        pos_hits += sum(1 for sym in _POSITIVE_EMOJIS if sym.casefold() in lower)
        neg_hits += sum(1 for sym in _NEGATIVE_EMOJIS if sym.casefold() in lower)

        diff = pos_hits - neg_hits
        if diff > 0:
            score = min(0.97, round(0.62 + 0.09 * diff, 4))
            return "positive", score
        if diff < 0:
            score = min(0.97, round(0.62 + 0.09 * abs(diff), 4))
            return "negative", score

        # Trung lập (hoặc tín hiệu tích cực/tiêu cực cân bằng nhau)
        neutral_score = 0.72 if pos_hits == 0 else 0.55
        return "neutral", neutral_score

    def predict_batch(self, texts: Sequence[Any]) -> list[tuple[str, float]]:
        if not texts:
            return []
        return [self.predict_one(text) for text in texts]


class JoblibSentimentPredictor:
    """Adapter cắm trực tiếp file ``model.joblib`` (TF-IDF + LR/MNB) từ TV2."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_name: str | None = None,
        preprocessor: Callable[[str], str] | None = None,
    ) -> None:
        import joblib

        path = Path(model_path)
        if path.is_dir():
            candidate = path / "model.joblib"
            if not candidate.is_file():
                raise FileNotFoundError(f"Không tìm thấy 'model.joblib' trong thư mục: {path}")
            self.artifact_dir = path
            self.model_path = candidate
        elif path.is_file():
            self.artifact_dir = path.parent
            self.model_path = path
        else:
            raise FileNotFoundError(f"Không tìm thấy model joblib tại: {path}")

        self.pipeline = joblib.load(self.model_path)
        self.model_name = model_name or self._infer_model_name()
        self.preprocessor = preprocessor or self._load_optional_preprocessor()

    def _infer_model_name(self) -> str:
        meta_path = self.artifact_dir / "metrics.json"
        if meta_path.is_file():
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(payload, list) and payload and isinstance(payload[0], dict):
                    name = payload[0].get("model")
                    if name:
                        return str(name)
            except Exception:
                pass
        return f"joblib:{self.model_path.stem}"

    def _load_optional_preprocessor(self) -> Callable[[str], str]:
        return lambda text: text

    def predict_batch(self, texts: Sequence[Any]) -> list[tuple[str, float]]:
        if not texts:
            return []

        cleaned = [self.preprocessor(_safe_text(text)) for text in texts]

        if hasattr(self.pipeline, "predict_proba"):
            probs = np.asarray(self.pipeline.predict_proba(cleaned), dtype=float)
            classes = getattr(self.pipeline, "classes_", list(range(probs.shape[1])))
            best_idx = probs.argmax(axis=1)
            results: list[tuple[str, float]] = []
            for row_i, col_i in enumerate(best_idx):
                label = _normalize_label(classes[int(col_i)])
                score = round(float(probs[row_i, int(col_i)]), 4)
                results.append((label, score))
            return results

        preds = self.pipeline.predict(cleaned)
        return [(_normalize_label(pred), 1.0) for pred in preds]


_PREDICTOR_CACHE: dict[tuple[str, str], SentimentPredictor] = {}


def build_predictor(
    backend: str = "mock",
    model_path: str | Path | None = None,
) -> SentimentPredictor:
    """Khởi tạo bộ dự đoán cảm xúc theo backend ('mock' hoặc 'joblib')."""
    kind = (backend or "mock").strip().lower()
    if kind == "mock":
        return MockSentimentPredictor()
    if kind == "joblib":
        if not model_path:
            raise ValueError("Backend 'joblib' yêu cầu truyền đường dẫn model_path.")
        return JoblibSentimentPredictor(model_path)
    raise ValueError(f"Backend inference không được hỗ trợ: {backend!r}. Chỉ hỗ trợ: mock, joblib")


def get_cached_predictor(
    backend: str = "mock",
    model_path: str | Path | None = None,
) -> SentimentPredictor:
    """Cache predictor theo tiến trình worker để Spark không nạp lại model trên từng batch."""
    key = ((backend or "mock").strip().lower(), str(Path(model_path).resolve()) if model_path else "")
    predictor = _PREDICTOR_CACHE.get(key)
    if predictor is None:
        predictor = build_predictor(backend=backend, model_path=model_path)
        _PREDICTOR_CACHE[key] = predictor
    return predictor


def predict_pandas_dataframe(
    df: pd.DataFrame,
    *,
    predictor: SentimentPredictor | None = None,
    backend: str = "mock",
    model_path: str | Path | None = None,
    text_col: str = "clean_message",
) -> pd.DataFrame:
    """Gán cột sentiment_label, sentiment_score và model_name cho DataFrame Pandas."""
    active_predictor = predictor or get_cached_predictor(backend=backend, model_path=model_path)
    out = df.copy()
    if out.empty:
        out["sentiment_label"] = pd.Series(dtype="object")
        out["sentiment_score"] = pd.Series(dtype="float64")
        out["model_name"] = pd.Series(dtype="object")
        return out

    source_col = text_col if text_col in out.columns else "message"
    preds = active_predictor.predict_batch(out[source_col].tolist())
    out["sentiment_label"] = [label for label, _ in preds]
    out["sentiment_score"] = [float(score) for _, score in preds]
    out["model_name"] = active_predictor.model_name
    return out


def predict_spark_dataframe(
    df: Any,
    *,
    backend: str = "mock",
    model_path: str | Path | None = None,
    text_col: str = "clean_message",
) -> Any:
    """Gán cột sentiment_label, sentiment_score và model_name bằng PySpark pandas_udf (vectorized)."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    resolved_path = str(Path(model_path).resolve()) if model_path else None
    # Xác thực cấu hình trên driver trước khi chạy trên worker
    driver_predictor = get_cached_predictor(backend=backend, model_path=resolved_path)
    model_name = driver_predictor.model_name

    result_schema = StructType([
        StructField("sentiment_label", StringType(), True),
        StructField("sentiment_score", DoubleType(), True),
    ])

    @F.pandas_udf(result_schema)
    def _predict_udf(texts: pd.Series) -> pd.DataFrame:
        worker_predictor = get_cached_predictor(backend=backend, model_path=resolved_path)
        preds = worker_predictor.predict_batch(texts.tolist())
        return pd.DataFrame(preds, columns=["sentiment_label", "sentiment_score"])

    source_col = text_col if text_col in df.columns else "message"
    return (
        df.withColumn("_sentiment_pred", _predict_udf(F.col(source_col)))
        .withColumn("sentiment_label", F.col("_sentiment_pred.sentiment_label"))
        .withColumn("sentiment_score", F.col("_sentiment_pred.sentiment_score"))
        .withColumn("model_name", F.lit(model_name))
        .drop("_sentiment_pred")
    )


@lru_cache(maxsize=1)
def get_predictor(
    model_name: str,
    device: str = "cpu",
    batch_size: int | None = None,
    num_threads: int | None = None,
) -> Any:
    """Khởi tạo và tái sử dụng model theo cấu hình trong mỗi Python worker."""
    from src.inference.predictor import SentimentPredictor as RuntimeSentimentPredictor

    predictor = RuntimeSentimentPredictor(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        num_threads=num_threads,
    )
    from experiments.common.run_manager import record_worker_event

    record_worker_event("model_load", model_name=model_name)
    return predictor
