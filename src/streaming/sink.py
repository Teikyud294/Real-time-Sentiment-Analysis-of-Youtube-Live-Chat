"""Tầng lưu trữ Parquet (Hive-partitioned) và bộ đọc an toàn cho Spark & Dashboard."""

from __future__ import annotations

import os
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from configs.setting import (
    PARQUET_OUTPUT_COLUMNS,
    PARQUET_PARTITION_COLUMNS,
    SENTIMENT_LABELS,
)

TIMESTAMP_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "collected_at",
    "kafka_timestamp",
    "processed_at",
)

FLOAT_COLUMNS: tuple[str, ...] = (
    "sentiment_score",
    "kafka_latency_ms",
    "e2e_latency_ms",
)

STRING_COLUMNS: tuple[str, ...] = (
    "message_id",
    "video_id",
    "author",
    "message",
    "clean_message",
    "sentiment_label",
    "model_name",
    "event_date",
)

_PYARROW_FIELD_TYPES: dict[str, pa.DataType] = {
    "message_id": pa.string(),
    "video_id": pa.string(),
    "author": pa.string(),
    "message": pa.string(),
    "clean_message": pa.string(),
    "sentiment_label": pa.string(),
    "sentiment_score": pa.float64(),
    "model_name": pa.string(),
    "timestamp": pa.timestamp("us", tz="UTC"),
    "collected_at": pa.timestamp("us", tz="UTC"),
    "kafka_timestamp": pa.timestamp("us", tz="UTC"),
    "processed_at": pa.timestamp("us", tz="UTC"),
    "batch_id": pa.int64(),
    "kafka_latency_ms": pa.float64(),
    "e2e_latency_ms": pa.float64(),
    "event_date": pa.string(),
}


def get_pyarrow_schema(*, exclude_columns: Iterable[str] = ()) -> pa.Schema:
    """Trả về PyArrow schema chuẩn cho Parquet sink."""
    excluded = set(exclude_columns)
    fields = [
        pa.field(col, _PYARROW_FIELD_TYPES[col], nullable=True)
        for col in PARQUET_OUTPUT_COLUMNS
        if col not in excluded
    ]
    return pa.schema(fields)


def get_parquet_spark_schema() -> Any:
    """Trả về PySpark StructType chuẩn (lazy import để không ép cài/chạy JVM ở Dashboard)."""
    from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType, TimestampType

    return StructType([
        StructField("message_id", StringType(), True),
        StructField("video_id", StringType(), True),
        StructField("author", StringType(), True),
        StructField("message", StringType(), True),
        StructField("clean_message", StringType(), True),
        StructField("sentiment_label", StringType(), True),
        StructField("sentiment_score", DoubleType(), True),
        StructField("model_name", StringType(), True),
        StructField("timestamp", TimestampType(), True),
        StructField("collected_at", TimestampType(), True),
        StructField("kafka_timestamp", TimestampType(), True),
        StructField("processed_at", TimestampType(), True),
        StructField("batch_id", LongType(), True),
        StructField("kafka_latency_ms", DoubleType(), True),
        StructField("e2e_latency_ms", DoubleType(), True),
        StructField("event_date", StringType(), True),
    ])


def normalize_pandas_output(
    df: pd.DataFrame,
    *,
    batch_id: int = 0,
    model_name: str = "mock-lexicon",
    processed_at: datetime | None = None,
) -> pd.DataFrame:
    """Chuẩn hóa DataFrame Pandas về đúng schema output Parquet và tính tự động các cột latency."""
    if df.empty:
        return pd.DataFrame(columns=PARQUET_OUTPUT_COLUMNS)

    out = df.copy()
    now_utc = pd.Timestamp(processed_at or datetime.now(timezone.utc))
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    else:
        now_utc = now_utc.tz_convert("UTC")

    if "clean_message" not in out.columns:
        out["clean_message"] = out["message"] if "message" in out.columns else ""
    if "sentiment_label" not in out.columns:
        out["sentiment_label"] = "neutral"
    if "sentiment_score" not in out.columns:
        out["sentiment_score"] = 0.5
    if "model_name" not in out.columns:
        out["model_name"] = model_name
    if "batch_id" not in out.columns:
        out["batch_id"] = int(batch_id)
    if "processed_at" not in out.columns:
        out["processed_at"] = now_utc

    for col in TIMESTAMP_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NaT
        out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")

    out["processed_at"] = out["processed_at"].fillna(now_utc)
    out["timestamp"] = out["timestamp"].fillna(out["collected_at"]).fillna(out["processed_at"])

    if "kafka_latency_ms" not in out.columns:
        delta = (out["processed_at"] - out["kafka_timestamp"]).dt.total_seconds() * 1000.0
        out["kafka_latency_ms"] = delta.clip(lower=0.0)
    if "e2e_latency_ms" not in out.columns:
        delta = (out["processed_at"] - out["collected_at"]).dt.total_seconds() * 1000.0
        out["e2e_latency_ms"] = delta.clip(lower=0.0)

    if "event_date" not in out.columns or out["event_date"].isna().all():
        out["event_date"] = out["timestamp"].dt.strftime("%Y-%m-%d").fillna(now_utc.strftime("%Y-%m-%d"))

    for col in STRING_COLUMNS:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)

    out["video_id"] = out["video_id"].replace("", "unknown")
    out["sentiment_label"] = out["sentiment_label"].str.lower().where(
        out["sentiment_label"].str.lower().isin(SENTIMENT_LABELS), "neutral"
    )
    out["batch_id"] = pd.to_numeric(out["batch_id"], errors="coerce").fillna(batch_id).astype("int64")
    for col in FLOAT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out[list(PARQUET_OUTPUT_COLUMNS)].reset_index(drop=True)


def write_pandas_parquet(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    partition_by: tuple[str, ...] = PARQUET_PARTITION_COLUMNS,
    batch_id: int = 0,
    model_name: str = "mock-lexicon",
    processed_at: datetime | None = None,
) -> list[Path]:
    """Ghi DataFrame ra Parquet theo chuẩn Hive partition với atomic rename (.tmp -> .parquet)."""
    normalized = normalize_pandas_output(
        df, batch_id=batch_id, model_name=model_name, processed_at=processed_at
    )
    if normalized.empty:
        return []

    root = Path(output_path)
    root.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    part_cols = [c for c in partition_by if c in normalized.columns]

    if not part_cols:
        schema = get_pyarrow_schema()
        table = pa.Table.from_pandas(normalized, schema=schema, preserve_index=False)
        target = root / f"part-b{batch_id:05d}-{uuid.uuid4().hex[:8]}.parquet"
        tmp = target.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="snappy")
        os.replace(tmp, target)
        return [target]

    leaf_schema = get_pyarrow_schema(exclude_columns=part_cols)
    leaf_cols = [c for c in PARQUET_OUTPUT_COLUMNS if c not in part_cols]

    for keys, group in normalized.groupby(part_cols, sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        part_dir = root
        for col, val in zip(part_cols, keys):
            safe_val = urllib.parse.quote(str(val or "unknown"), safe=".-_")
            part_dir = part_dir / f"{col}={safe_val}"
        part_dir.mkdir(parents=True, exist_ok=True)

        leaf_df = group[leaf_cols].reset_index(drop=True)
        table = pa.Table.from_pandas(leaf_df, schema=leaf_schema, preserve_index=False)
        target = part_dir / f"part-b{batch_id:05d}-{uuid.uuid4().hex[:8]}.parquet"
        tmp = target.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="snappy")
        os.replace(tmp, target)
        written_files.append(target)

    return written_files


def prepare_spark_output(
    df: Any,
    *,
    batch_id: int,
    model_name: str = "mock-lexicon",
) -> Any:
    """Bổ sung cột processed_at, latency, batch_id, event_date và sắp xếp đúng schema Parquet trên Spark."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, LongType, StringType, TimestampType

    out = df
    cols = set(out.columns)

    if "clean_message" not in cols:
        out = out.withColumn("clean_message", F.col("message") if "message" in cols else F.lit(""))
    if "sentiment_label" not in cols:
        out = out.withColumn("sentiment_label", F.lit("neutral"))
    if "sentiment_score" not in cols:
        out = out.withColumn("sentiment_score", F.lit(0.5).cast(DoubleType()))
    if "model_name" not in cols:
        out = out.withColumn("model_name", F.lit(model_name))
    if "kafka_timestamp" not in cols:
        out = out.withColumn("kafka_timestamp", F.lit(None).cast(TimestampType()))
    if "collected_at" not in cols:
        out = out.withColumn("collected_at", F.lit(None).cast(TimestampType()))
    if "timestamp" not in cols:
        out = out.withColumn("timestamp", F.current_timestamp())

    out = out.withColumn("processed_at", F.current_timestamp())
    out = out.withColumn("batch_id", F.lit(int(batch_id)).cast(LongType()))

    kafka_delta = (F.col("processed_at").cast("double") - F.col("kafka_timestamp").cast("double")) * 1000.0
    e2e_delta = (F.col("processed_at").cast("double") - F.col("collected_at").cast("double")) * 1000.0

    out = out.withColumn(
        "kafka_latency_ms",
        F.when(F.col("kafka_timestamp").isNotNull(), F.greatest(F.lit(0.0), kafka_delta)).cast(DoubleType()),
    )
    out = out.withColumn(
        "e2e_latency_ms",
        F.when(F.col("collected_at").isNotNull(), F.greatest(F.lit(0.0), e2e_delta)).cast(DoubleType()),
    )
    out = out.withColumn(
        "event_date",
        F.date_format(F.coalesce(F.col("timestamp"), F.col("processed_at")), "yyyy-MM-dd"),
    )
    out = out.withColumn(
        "video_id",
        F.when(F.col("video_id").isNull() | (F.trim(F.col("video_id")) == ""), F.lit("unknown")).otherwise(
            F.col("video_id").cast(StringType())
        ),
    )

    return out.select(*PARQUET_OUTPUT_COLUMNS)


def write_spark_parquet(
    df: Any,
    output_path: str | Path,
    *,
    batch_id: int,
    model_name: str = "mock-lexicon",
    partition_by: tuple[str, ...] = PARQUET_PARTITION_COLUMNS,
    mode: str = "append",
) -> Any:
    """Chuẩn hóa schema và ghi Spark DataFrame ra Parquet theo Hive partition."""
    prepared = prepare_spark_output(df, batch_id=batch_id, model_name=model_name)
    writer = prepared.write.mode(mode)
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    writer.parquet(str(output_path))
    return prepared


def _is_committed_parquet_file(path: Path, root: Path) -> bool:
    """Chỉ chọn file .parquet đã commit xong, bỏ qua thư mục tạm của Spark và file .tmp."""
    if not path.is_file() or path.suffix != ".parquet":
        return False
    if path.name.startswith((".", "_")):
        return False
    rel_parts = path.relative_to(root).parts[:-1]
    return not any(
        part.startswith((".", "_")) or "_temporary" in part or ".spark-staging" in part
        for part in rel_parts
    )


def _extract_hive_partitions(path: Path, root: Path) -> dict[str, str]:
    partitions: dict[str, str] = {}
    for part in path.relative_to(root).parts[:-1]:
        if "=" in part:
            key, raw_val = part.split("=", 1)
            partitions[key] = urllib.parse.unquote(raw_val)
    return partitions


def read_parquet_messages(
    output_path: str | Path,
    *,
    video_id: str | None = None,
    sentiment_labels: Iterable[str] | None = None,
    start_time: datetime | pd.Timestamp | None = None,
    end_time: datetime | pd.Timestamp | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Đọc an toàn các file Parquet đã commit (chịu lỗi khi Spark đang append đồng thời)."""
    root = Path(output_path)
    if not root.exists():
        return pd.DataFrame(columns=PARQUET_OUTPUT_COLUMNS)

    parquet_files = sorted(p for p in root.rglob("*.parquet") if _is_committed_parquet_file(p, root))
    if not parquet_files:
        return pd.DataFrame(columns=PARQUET_OUTPUT_COLUMNS)

    frames: list[pd.DataFrame] = []
    for file_path in parquet_files:
        partitions = _extract_hive_partitions(file_path, root)
        if video_id and "video_id" in partitions and partitions["video_id"] != video_id:
            continue
        try:
            frame = pq.read_table(file_path).to_pandas()
        except Exception:
            # Bỏ qua file đang được ghi dở / chưa commit hoàn toàn
            continue
        if frame.empty:
            continue
        for key, value in partitions.items():
            if key not in frame.columns:
                frame[key] = value
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=PARQUET_OUTPUT_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    for col in PARQUET_OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    for col in TIMESTAMP_COLUMNS:
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    for col in FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["batch_id"] = pd.to_numeric(df["batch_id"], errors="coerce")

    if video_id:
        df = df.loc[df["video_id"] == video_id]
    if sentiment_labels is not None:
        allowed = {s.lower() for s in sentiment_labels}
        df = df.loc[df["sentiment_label"].str.lower().isin(allowed)]
    if start_time is not None:
        start_ts = pd.Timestamp(start_time)
        start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
        df = df.loc[df["timestamp"] >= start_ts]
    if end_time is not None:
        end_ts = pd.Timestamp(end_time)
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        df = df.loc[df["timestamp"] <= end_ts]

    df = df[list(PARQUET_OUTPUT_COLUMNS)].sort_values(
        ["timestamp", "processed_at"], ascending=[False, False], na_position="last"
    )
    if limit is not None and limit > 0:
        df = df.head(limit)
    return df.reset_index(drop=True)
