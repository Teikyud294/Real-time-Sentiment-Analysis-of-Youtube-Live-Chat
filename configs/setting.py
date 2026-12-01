"""Cấu hình tập trung và giao ước schema output cho hệ thống streaming (Parquet)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]

SENTIMENT_LABELS: tuple[str, ...] = ("positive", "negative", "neutral")
LABEL_ID_TO_NAME: dict[int, str] = {0: "positive", 1: "negative", 2: "neutral"}
LABEL_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in LABEL_ID_TO_NAME.items()}

VALID_DOMAINS: tuple[str, ...] = ("esports", "football", "music")
DOMAIN_ALIASES: dict[str, str] = {
    "esport": "esports",
    "esports": "esports",
    "football": "football",
    "sports": "football",
    "music": "music",
}

PARQUET_OUTPUT_COLUMNS: tuple[str, ...] = (
    "message_id",
    "video_id",
    "author",
    "message",
    "clean_message",
    "sentiment_label",
    "sentiment_score",
    "model_name",
    "timestamp",
    "collected_at",
    "kafka_timestamp",
    "processed_at",
    "batch_id",
    "kafka_latency_ms",
    "e2e_latency_ms",
    "event_date",
)

PARQUET_PARTITION_COLUMNS: tuple[str, ...] = ("event_date", "video_id")


def normalize_domain(domain: str) -> str:
    """Chuẩn hóa tên domain và báo lỗi sớm nếu không hợp lệ."""
    key = (domain or "").strip().casefold()
    if key not in DOMAIN_ALIASES:
        raise ValueError(
            f"Domain không hợp lệ: {domain!r}. Chỉ hỗ trợ: {', '.join(VALID_DOMAINS)}"
        )
    return DOMAIN_ALIASES[key]


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT_DIR / path


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Biến môi trường {name} phải là số nguyên, nhận được: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"Biến môi trường {name} phải >= {minimum}, nhận được: {value}")
    return value


@dataclass(frozen=True)
class Settings:
    """Toàn bộ tham số cấu hình cho Kafka, Spark Streaming, Parquet Sink và Dashboard."""

    kafka_bootstrap_servers: str = "localhost:9092"
    topic_name: str = "youtube-live-chat"
    stream_mode: str = "replay"  # "online" | "replay"
    target_rate: int = 100
    chat_domain: str = "esports"

    spark_version: str = "3.5.6"
    scala_version: str = "2.12"
    spark_master: str = "local[*]"

    output_parquet_path: Path = ROOT_DIR / "output" / "parquet"
    checkpoint_path: Path = ROOT_DIR / "checkpoints" / "spark_streaming" / "sentiment_stream"
    metrics_dir: Path = ROOT_DIR / "output" / "metrics"
    run_id: str = "default"

    sentiment_model_backend: str = "mock"  # "mock" | "joblib"
    sentiment_model_path: Path | None = None

    dashboard_refresh_seconds: int = 5

    @property
    def kafka_topic(self) -> str:
        """Tên Kafka topic tương ứng với chế độ chạy online hoặc replay."""
        if self.stream_mode == "replay":
            return f"{self.topic_name}-benchmark-{self.target_rate}msg-s"
        return self.topic_name

    @property
    def spark_kafka_package(self) -> str:
        return f"org.apache.spark:spark-sql-kafka-0-10_{self.scala_version}:{self.spark_version}"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        if env_file is not None:
            load_dotenv(env_file, override=True)
        else:
            load_dotenv()

        stream_mode = (os.getenv("STREAM_MODE") or "replay").strip().lower()
        if stream_mode not in {"online", "replay"}:
            raise ValueError(f"STREAM_MODE phải là 'online' hoặc 'replay', nhận được: {stream_mode!r}")

        backend = (os.getenv("SENTIMENT_MODEL_BACKEND") or "mock").strip().lower()
        if backend not in {"mock", "joblib"}:
            raise ValueError(
                f"SENTIMENT_MODEL_BACKEND phải là 'mock' hoặc 'joblib', nhận được: {backend!r}"
            )

        raw_model_path = (os.getenv("SENTIMENT_MODEL_PATH") or "").strip()
        model_path = _resolve_path(raw_model_path) if raw_model_path else None

        return cls(
            kafka_bootstrap_servers=(os.getenv("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092").strip(),
            topic_name=(os.getenv("TOPIC_NAME") or "youtube-live-chat").strip(),
            stream_mode=stream_mode,
            target_rate=_env_int("TARGET_RATE", 100, minimum=1),
            chat_domain=normalize_domain(os.getenv("CHAT_DOMAIN") or "esports"),
            spark_version=(os.getenv("SPARK_VERSION") or "3.5.6").strip(),
            scala_version=(os.getenv("SCALA_VERSION") or "2.12").strip(),
            spark_master=(os.getenv("SPARK_MASTER") or "local[*]").strip(),
            output_parquet_path=_resolve_path(os.getenv("OUTPUT_PARQUET_PATH") or "output/parquet"),
            checkpoint_path=_resolve_path(
                os.getenv("CHECKPOINT_PATH") or "checkpoints/spark_streaming/sentiment_stream"
            ),
            metrics_dir=_resolve_path(os.getenv("METRICS_DIR") or "output/metrics"),
            run_id=(os.getenv("RUN_ID") or "default").strip() or "default",
            sentiment_model_backend=backend,
            sentiment_model_path=model_path,
            dashboard_refresh_seconds=_env_int("DASHBOARD_REFRESH_SECONDS", 5, minimum=1),
        )

    def validate_streaming(self) -> None:
        """Kiểm tra nhanh các tham số bắt buộc trước khi khởi chạy Spark Streaming."""
        missing = [
            name
            for name, value in (
                ("KAFKA_BOOTSTRAP_SERVERS", self.kafka_bootstrap_servers),
                ("TOPIC_NAME", self.topic_name),
                ("SPARK_VERSION", self.spark_version),
                ("SCALA_VERSION", self.scala_version),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"Thiếu cấu hình bắt buộc cho Spark Streaming: {', '.join(missing)}")
        if self.sentiment_model_backend == "joblib" and (
            self.sentiment_model_path is None or not self.sentiment_model_path.exists()
        ):
            raise FileNotFoundError(
                f"Không tìm thấy model joblib tại SENTIMENT_MODEL_PATH={self.sentiment_model_path}"
            )


def load_settings(env_file: str | Path | None = None) -> Settings:
    return Settings.from_env(env_file=env_file)
