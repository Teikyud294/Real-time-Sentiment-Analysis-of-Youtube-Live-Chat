"""Đọc Kafka prediction, commit PostgreSQL trước rồi mới commit Kafka offset."""

from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from kafka import KafkaConsumer, TopicPartition
from kafka.structs import OffsetAndMetadata

from src.database.repository import PredictionRepository

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS = {0: "positive", 1: "negative", 2: "neutral"}
STOP_REQUESTED = False


def request_stop(signum: int, frame: Any) -> None:
    """Đợi batch hiện tại kết thúc khi nhận SIGTERM hoặc Ctrl+C."""
    global STOP_REQUESTED
    STOP_REQUESTED = True


def load_config(path: Path) -> dict[str, Any]:
    """Đọc YAML và xác minh tham số Kafka/database cần thiết."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Database config must be a mapping")
    kafka, database = config.get("kafka"), config.get("database")
    if not isinstance(kafka, dict) or not isinstance(database, dict):
        raise ValueError("Database config requires kafka and database sections")
    for key in ("bootstrap_servers", "topic", "group_id"):
        if not isinstance(kafka.get(key), str) or not kafka[key]:
            raise ValueError(f"Invalid kafka.{key}")
    for key in ("poll_timeout_ms", "batch_size"):
        if type(kafka.get(key)) is not int or kafka[key] < 1:
            raise ValueError(f"kafka.{key} must be a positive integer")
    for key in ("host", "name_env", "user_env", "password_env", "schema"):
        if not isinstance(database.get(key), str) or not database[key]:
            raise ValueError(f"Invalid database.{key}")
    if type(database.get("port")) is not int or database["port"] < 1:
        raise ValueError("database.port must be a positive integer")
    return config


def aware_time(value: Any, name: str) -> datetime:
    """Chỉ nhận ISO timestamp có timezone; không tự gán múi giờ cho nguồn."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone")
    return parsed


def prepare_record(message: Any) -> dict[str, Any]:
    """Kiểm tra Kafka key, output Spark, nhãn, xác suất và các timestamp."""
    try:
        record = json.loads(message.value.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid_kafka_json") from error
    if not isinstance(record, dict):
        raise ValueError("invalid_kafka_json")
    required = (
        "output_id", "message_id", "video_id", "domain", "message",
        "clean_message", "timestamp", "collected_at", "kafka_timestamp",
        "processed_at", "model_name", "model_version", "source_topic",
        "source_partition", "source_offset", "label", "sentiment",
        "confidence", "probabilities",
    )
    if any(record.get(name) is None for name in required):
        raise ValueError("missing_required_fields")
    for name in ("output_id", "message_id", "video_id", "message", "clean_message",
                 "timestamp", "model_name", "model_version", "source_topic"):
        if not isinstance(record[name], str) or not record[name].strip():
            raise ValueError("missing_required_fields")
    if record["domain"] not in ("esports", "football", "music"):
        raise ValueError("invalid_domain")
    if type(record["label"]) is not int or record["label"] not in LABELS:
        raise ValueError("invalid_sentiment_label")
    if record["sentiment"] != LABELS[record["label"]]:
        raise ValueError("invalid_sentiment_label")
    try:
        key = message.key.decode("utf-8")
    except (AttributeError, UnicodeError) as error:
        raise ValueError("invalid_event_identity") from error
    if key != record["output_id"]:
        raise ValueError("invalid_event_identity")
    probabilities = record["probabilities"]
    if not isinstance(probabilities, dict) or set(probabilities) != set(LABELS.values()):
        raise ValueError("invalid_probability_format")
    if any(type(value) not in (int, float) or not math.isfinite(value)
           or value < 0 or value > 1 for value in probabilities.values()):
        raise ValueError("invalid_probability_format")
    confidence = record["confidence"]
    if type(confidence) not in (int, float) or not math.isfinite(confidence):
        raise ValueError("invalid_probability_format")
    if abs(sum(probabilities.values()) - 1) > 1e-5:
        raise ValueError("invalid_probability_format")
    if abs(confidence - probabilities[record["sentiment"]]) > 1e-6:
        raise ValueError("invalid_probability_format")
    for name in ("collected_at", "kafka_timestamp", "processed_at"):
        record[name] = aware_time(record[name], name)
    if record.get("produced_at") is not None:
        record["produced_at"] = aware_time(record["produced_at"], "produced_at")
    for name in ("source_partition", "source_offset"):
        try:
            record[name] = int(record[name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid_{name}") from error
        if record[name] < 0:
            raise ValueError(f"invalid_{name}")
    record["source_timestamp"] = record.pop("timestamp")
    record["run_id"] = record.get("run_id")
    record["output_kafka_topic"] = message.topic
    record["output_kafka_partition"] = message.partition
    record["output_kafka_offset"] = message.offset
    return record


def process_poll(polled: dict[Any, list[Any]], repository: PredictionRepository,
                 consumer: KafkaConsumer, metrics_path: Path | None = None,
                 run_id: str | None = None) -> tuple[int, int, int]:
    """Validate toàn batch, DB commit, rồi commit next offsets từng partition."""
    records = []
    offsets = {}
    for partition, messages in polled.items():
        for message in messages:
            try:
                records.append(prepare_record(message))
            except ValueError as error:
                LOGGER.error(
                    "Rejected %s:%s:%s reason=%s; offsets not committed",
                    message.topic, message.partition, message.offset, error,
                )
                raise
        if messages:
            offsets[TopicPartition(partition.topic, partition.partition)] = (
                OffsetAndMetadata(messages[-1].offset + 1, "", -1)
            )
    if not records:
        return 0, 0, 0
    started_ns = time.perf_counter_ns()
    inserted = repository.insert_batch(records)
    committed_at = datetime.now(timezone.utc)
    transaction_ms = (time.perf_counter_ns() - started_ns) / 1e6
    if metrics_path:
        from experiments.common.run_manager import append_csv

        inserted_keys = set(repository.inserted_events)
        for record in records:
            identity = (
                record["output_id"], record["model_name"],
                record["model_version"], record["run_id"] or "",
            )
            if identity not in inserted_keys:
                continue
            inserted_keys.remove(identity)
            produced_at = record.get("produced_at")
            latency = None
            status = "unavailable_missing_produced_at"
            if produced_at is not None:
                latency = (committed_at - produced_at).total_seconds() * 1000
                status = "valid" if latency >= 0 else "invalid_negative_clock_skew"
            sample = {
                "run_id": record["run_id"], "message_id": record["message_id"],
                "output_id": record["output_id"],
                "model_name": record["model_name"],
                "model_version": record["model_version"],
                "produced_at": produced_at.isoformat() if produced_at else None,
                "db_commit_observed_at": committed_at.isoformat(),
                "end_to_end_latency_ms": latency if status == "valid" else None,
                "measurement_status": status,
            }
            append_csv(metrics_path / "latency_metrics.csv", sample, list(sample))
    # Nếu commit Kafka lỗi sau DB commit, unique constraint xử lý redelivery.
    offset_status = "failed"
    try:
        consumer.commit(offsets=offsets)
        offset_status = "committed"
    finally:
        if metrics_path:
            from experiments.common.run_manager import append_csv

            sample = {
                "run_id": run_id, "recorded_at": datetime.now(timezone.utc).isoformat(),
                "received_count": len(records), "inserted_count": inserted,
                "duplicate_count": len(records) - inserted,
                "rejected_count": 0, "failed_count": 0,
                "database_transaction_ms": transaction_ms,
                "db_commit_observed_at": committed_at.isoformat(),
                "kafka_offset_commit_status": offset_status,
            }
            append_csv(metrics_path / "database_metrics.csv", sample, list(sample))
    duplicates = len(records) - inserted
    LOGGER.info(
        "received=%d inserted=%d duplicate=%d rejected=0 failed=0",
        len(records), inserted, duplicates,
    )
    return len(records), inserted, duplicates


def main() -> None:
    """Chạy consumer liên tục hoặc một poll để phục vụ smoke test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs/database.yaml")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--migrate-only", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--metrics-root", type=Path,
                        default=PROJECT_ROOT / "output/experiments")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    repository = PredictionRepository(config["database"])
    consumer = None
    metrics_path = args.metrics_root / args.run_id if args.run_id else None
    try:
        repository.migrate()
        if args.migrate_only:
            LOGGER.info("database migration complete")
            return
        kafka = config["kafka"]
        consumer = KafkaConsumer(
            kafka["topic"], bootstrap_servers=kafka["bootstrap_servers"],
            group_id=kafka["group_id"], enable_auto_commit=False,
            auto_offset_reset="earliest", max_poll_records=kafka["batch_size"],
            max_poll_interval_ms=300000,
        )
        prefetched = {}
        if args.run_id:
            deadline = time.monotonic() + 30
            while not consumer.assignment() and time.monotonic() < deadline:
                prefetched = consumer.poll(timeout_ms=1000)
            if not consumer.assignment():
                raise TimeoutError("Kafka consumer group assignment not ready")
            LOGGER.info("consumer_ready run_id=%s partitions=%d",
                        args.run_id, len(consumer.assignment()))
        idle_polls = 0
        while not STOP_REQUESTED:
            polled = prefetched or consumer.poll(
                timeout_ms=kafka["poll_timeout_ms"], max_records=kafka["batch_size"])
            prefetched = {}
            try:
                process_poll(polled, repository, consumer, metrics_path, args.run_id)
            except Exception as error:
                if metrics_path:
                    from experiments.common.run_manager import append_csv

                    sample = {
                        "run_id": args.run_id,
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                        "stage": "database_consumer",
                        "reason": str(error),
                        "error_type": type(error).__name__,
                    }
                    append_csv(metrics_path / "errors.csv", sample, list(sample))
                raise
            idle_polls = 0 if polled else idle_polls + 1
            if args.once and (polled or idle_polls >= 10):
                break
    finally:
        if consumer is not None:
            consumer.close(autocommit=False)
        repository.close()


if __name__ == "__main__":
    main()
