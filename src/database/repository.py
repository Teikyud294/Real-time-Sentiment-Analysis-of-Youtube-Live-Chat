"""Ghi dự đoán vào PostgreSQL bằng transaction và unique event identity."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COLUMNS = (
    "output_id", "message_id", "video_id", "domain", "message", "clean_message",
    "source_timestamp", "collected_at", "produced_at", "kafka_timestamp",
    "processed_at", "label", "sentiment", "confidence", "probabilities",
    "model_name", "model_version", "run_id", "source_topic", "source_partition",
    "source_offset", "output_kafka_topic", "output_kafka_partition",
    "output_kafka_offset",
)


class PredictionRepository:
    """Giữ một kết nối PostgreSQL và commit một batch tại một thời điểm."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Đọc credentials từ biến môi trường, không ghi chúng vào log."""
        self.schema = config["schema"]
        credentials = {
            "dbname": os.environ[config["name_env"]],
            "user": os.environ[config["user_env"]],
            "password": os.environ[config["password_env"]],
        }
        self.connection = psycopg.connect(
            host=config["host"], port=config["port"],
            connect_timeout=10, **credentials,
        )
        self.inserted_events: list[tuple[str, str, str, str]] = []

    def migrate(self) -> None:
        """Tạo schema và bảng/index nếu thiếu; giữ nguyên dữ liệu hiện có."""
        statements = (PROJECT_ROOT / "sql/init.sql").read_text(encoding="utf-8")
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                    sql.Identifier(self.schema),
                ))
                cursor.execute(sql.SQL("SET search_path TO {}, public").format(
                    sql.Identifier(self.schema),
                ))
                cursor.execute(statements)
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise

    def insert_batch(self, records: list[dict[str, Any]]) -> int:
        """Insert theo batch; trả số row mới sau khi DB commit thành công."""
        if not records:
            return 0
        fields = sql.SQL(", ").join(map(sql.Identifier, COLUMNS))
        placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in COLUMNS)
        statement = sql.SQL(
            "INSERT INTO sentiment_predictions ({}) VALUES ({}) "
            "ON CONFLICT ON CONSTRAINT sentiment_event_unique DO NOTHING "
            "RETURNING output_id, model_name, model_version, run_scope"
        ).format(fields, placeholders)
        values = []
        for record in records:
            row = []
            for column in COLUMNS:
                value = record[column]
                row.append(Jsonb(value) if column == "probabilities" else value)
            values.append(tuple(row))
        try:
            with self.connection.cursor() as cursor:
                cursor.executemany(statement, values, returning=True)
                inserted_events = []
                while True:
                    inserted_events.extend(cursor.fetchall())
                    if not cursor.nextset():
                        break
            self.connection.commit()
            self.inserted_events = inserted_events
            return len(inserted_events)
        except Exception:
            self.connection.rollback()
            self.inserted_events = []
            raise

    def close(self) -> None:
        """Đóng kết nối khi dừng consumer."""
        self.connection.close()
