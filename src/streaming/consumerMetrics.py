"""Ghi nhận và tổng hợp metrics cho Spark Structured Streaming (Phase 6 & Phase 7)."""

from __future__ import annotations

import csv
import ctypes
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

METRIC_COLUMNS: tuple[str, ...] = (
    "recorded_at",
    "run_id",
    "mode",
    "target_rate",
    "model_name",
    "batch_id",
    "total_count",
    "valid_count",
    "invalid_count",
    "spark_processing_ms",
    "throughput_msg_s",
    "kafka_latency_mean_ms",
    "kafka_latency_p95_ms",
    "e2e_latency_mean_ms",
    "e2e_latency_p95_ms",
    "e2e_latency_p99_ms",
    "process_rss_mb",
)

NUMERIC_METRIC_COLUMNS: tuple[str, ...] = (
    "target_rate",
    "batch_id",
    "total_count",
    "valid_count",
    "invalid_count",
    "spark_processing_ms",
    "throughput_msg_s",
    "kafka_latency_mean_ms",
    "kafka_latency_p95_ms",
    "e2e_latency_mean_ms",
    "e2e_latency_p95_ms",
    "e2e_latency_p99_ms",
    "process_rss_mb",
)


def _sanitize_run_id(run_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (run_id or "default").strip()).strip("._")
    return cleaned or "default"


def get_process_rss_mb() -> float | None:
    """Lấy dung lượng RAM (RSS, đơn vị MiB) của tiến trình hiện tại mà không phụ thuộc psutil."""
    try:
        import psutil  # type: ignore[import-not-found]

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            return None
        return None

    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except Exception:
        return None


def compute_latency_stats(
    values: Iterable[float | int | None] | pd.Series | np.ndarray | None,
) -> tuple[float | None, float | None, float | None]:
    """Tính (mean, p95, p99) theo ms, bỏ qua NaN/None và giá trị âm do lệch đồng hồ."""
    if values is None:
        return None, None, None

    array = pd.to_numeric(pd.Series(list(values) if not isinstance(values, (pd.Series, np.ndarray)) else values), errors="coerce")
    valid = array.dropna().to_numpy(dtype=float)
    valid = valid[np.isfinite(valid) & (valid >= 0.0)]
    if valid.size == 0:
        return None, None, None

    return (
        round(float(np.mean(valid)), 2),
        round(float(np.percentile(valid, 95)), 2),
        round(float(np.percentile(valid, 99)), 2),
    )


@dataclass(frozen=True)
class BatchMetricRecord:
    recorded_at: str
    run_id: str
    mode: str
    target_rate: int
    model_name: str
    batch_id: int
    total_count: int
    valid_count: int
    invalid_count: int
    spark_processing_ms: float
    throughput_msg_s: float
    kafka_latency_mean_ms: float | None = None
    kafka_latency_p95_ms: float | None = None
    e2e_latency_mean_ms: float | None = None
    e2e_latency_p95_ms: float | None = None
    e2e_latency_p99_ms: float | None = None
    process_rss_mb: float | None = None


class ConsumerMetricsLogger:
    """Lưu lịch sử metrics của từng micro-batch ra CSV phục vụ Dashboard và benchmark Phase 7."""

    def __init__(
        self,
        metrics_dir: str | Path,
        *,
        run_id: str = "default",
        mode: str = "replay",
        target_rate: int = 100,
        model_name: str = "mock-lexicon",
    ) -> None:
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = _sanitize_run_id(run_id)
        self.mode = mode
        self.target_rate = int(target_rate)
        self.model_name = model_name
        self.csv_path = self.metrics_dir / f"consumer_metrics_{self.run_id}.csv"

    def _append_record(self, record: BatchMetricRecord) -> None:
        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
            if write_header:
                writer.writeheader()
            row = asdict(record)
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})

    def record_batch(
        self,
        *,
        batch_id: int,
        total_count: int,
        valid_count: int,
        elapsed_seconds: float,
        kafka_latencies_ms: Iterable[float | None] | pd.Series | np.ndarray | None = None,
        e2e_latencies_ms: Iterable[float | None] | pd.Series | np.ndarray | None = None,
        recorded_at: datetime | None = None,
        model_name: str | None = None,
        process_rss_mb: float | None = None,
    ) -> BatchMetricRecord:
        """Ghi nhận metrics cho một micro-batch từ dữ liệu Python/Pandas."""
        total = max(0, int(total_count))
        valid = max(0, min(int(valid_count), total))
        invalid = total - valid
        elapsed = max(0.0, float(elapsed_seconds))

        processing_ms = round(elapsed * 1000.0, 2)
        throughput = round(total / elapsed, 2) if elapsed > 0 else 0.0

        kafka_mean, kafka_p95, _ = compute_latency_stats(kafka_latencies_ms)
        e2e_mean, e2e_p95, e2e_p99 = compute_latency_stats(e2e_latencies_ms)
        ts = (recorded_at or datetime.now(timezone.utc)).astimezone(timezone.utc)

        record = BatchMetricRecord(
            recorded_at=ts.isoformat(timespec="microseconds"),
            run_id=self.run_id,
            mode=self.mode,
            target_rate=self.target_rate,
            model_name=model_name or self.model_name,
            batch_id=int(batch_id),
            total_count=total,
            valid_count=valid,
            invalid_count=invalid,
            spark_processing_ms=processing_ms,
            throughput_msg_s=throughput,
            kafka_latency_mean_ms=kafka_mean,
            kafka_latency_p95_ms=kafka_p95,
            e2e_latency_mean_ms=e2e_mean,
            e2e_latency_p95_ms=e2e_p95,
            e2e_latency_p99_ms=e2e_p99,
            process_rss_mb=get_process_rss_mb() if process_rss_mb is None else process_rss_mb,
        )
        self._append_record(record)
        return record

    def record_spark_batch(
        self,
        *,
        batch_id: int,
        total_count: int,
        valid_df: Any,
        elapsed_seconds: float,
        model_name: str | None = None,
    ) -> BatchMetricRecord:
        """Tính count + latency trung bình/p95/p99 trong 1 lần tổng hợp Spark duy nhất."""
        from pyspark.sql import functions as F

        columns = set(valid_df.columns)
        agg_exprs = [F.count(F.lit(1)).alias("valid_count")]

        if "kafka_latency_ms" in columns:
            kafka_col = F.when(F.col("kafka_latency_ms") >= 0, F.col("kafka_latency_ms"))
            agg_exprs.extend([
                F.avg(kafka_col).alias("kafka_mean"),
                F.expr("percentile_approx(CASE WHEN kafka_latency_ms >= 0 THEN kafka_latency_ms END, 0.95)").alias("kafka_p95"),
            ])
        if "e2e_latency_ms" in columns:
            e2e_col = F.when(F.col("e2e_latency_ms") >= 0, F.col("e2e_latency_ms"))
            agg_exprs.extend([
                F.avg(e2e_col).alias("e2e_mean"),
                F.expr("percentile_approx(CASE WHEN e2e_latency_ms >= 0 THEN e2e_latency_ms END, 0.95)").alias("e2e_p95"),
                F.expr("percentile_approx(CASE WHEN e2e_latency_ms >= 0 THEN e2e_latency_ms END, 0.99)").alias("e2e_p99"),
            ])

        stats = valid_df.agg(*agg_exprs).collect()[0].asDict()
        valid = int(stats.get("valid_count") or 0)
        total = max(int(total_count), valid)
        invalid = total - valid
        elapsed = max(0.0, float(elapsed_seconds))

        def _round_opt(value: Any) -> float | None:
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                return None
            return round(float(value), 2)

        record = BatchMetricRecord(
            recorded_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            run_id=self.run_id,
            mode=self.mode,
            target_rate=self.target_rate,
            model_name=model_name or self.model_name,
            batch_id=int(batch_id),
            total_count=total,
            valid_count=valid,
            invalid_count=invalid,
            spark_processing_ms=round(elapsed * 1000.0, 2),
            throughput_msg_s=round(total / elapsed, 2) if elapsed > 0 else 0.0,
            kafka_latency_mean_ms=_round_opt(stats.get("kafka_mean")),
            kafka_latency_p95_ms=_round_opt(stats.get("kafka_p95")),
            e2e_latency_mean_ms=_round_opt(stats.get("e2e_mean")),
            e2e_latency_p95_ms=_round_opt(stats.get("e2e_p95")),
            e2e_latency_p99_ms=_round_opt(stats.get("e2e_p99")),
            process_rss_mb=get_process_rss_mb(),
        )
        self._append_record(record)
        return record


def read_metrics(metrics_dir: str | Path, *, run_id: str | None = None) -> pd.DataFrame:
    """Đọc toàn bộ (hoặc 1 run cụ thể) file CSV metrics vào DataFrame chuẩn hóa."""
    root = Path(metrics_dir)
    if not root.exists():
        return pd.DataFrame(columns=METRIC_COLUMNS)

    if run_id:
        candidates = [root / f"consumer_metrics_{_sanitize_run_id(run_id)}.csv"]
        paths = [p for p in candidates if p.is_file()]
    else:
        paths = sorted(root.glob("consumer_metrics_*.csv"))

    frames: list[pd.DataFrame] = []
    for path in paths:
        try:
            if path.stat().st_size == 0:
                continue
            df = pd.read_csv(path, encoding="utf-8")
            if not df.empty:
                frames.append(df)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=METRIC_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    for col_name in METRIC_COLUMNS:
        if col_name not in combined.columns:
            combined[col_name] = np.nan

    combined["recorded_at"] = pd.to_datetime(combined["recorded_at"], utc=True, errors="coerce")
    for col_name in NUMERIC_METRIC_COLUMNS:
        combined[col_name] = pd.to_numeric(combined[col_name], errors="coerce")

    combined = combined[list(METRIC_COLUMNS)].sort_values(
        ["recorded_at", "batch_id"], ascending=[True, True], na_position="last"
    )
    return combined.reset_index(drop=True)


def summarize_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Tổng hợp chỉ số vận hành chính từ DataFrame metrics."""
    if df.empty:
        return {
            "batches": 0,
            "total_messages": 0,
            "valid_messages": 0,
            "invalid_messages": 0,
            "error_rate_pct": 0.0,
            "mean_throughput_msg_s": 0.0,
            "peak_throughput_msg_s": 0.0,
            "mean_spark_processing_ms": 0.0,
            "p95_spark_processing_ms": 0.0,
            "mean_kafka_latency_ms": None,
            "mean_e2e_latency_ms": None,
            "p95_e2e_latency_ms": None,
            "max_rss_mb": None,
        }

    total_messages = int(df["total_count"].fillna(0).sum())
    valid_messages = int(df["valid_count"].fillna(0).sum())
    invalid_messages = int(df["invalid_count"].fillna(0).sum())
    error_rate_pct = round((invalid_messages / total_messages) * 100.0, 2) if total_messages > 0 else 0.0

    def _safe_stat(series: pd.Series, fn: str) -> float | None:
        clean = pd.to_numeric(series, errors="coerce").dropna()
        if clean.empty:
            return None
        if fn == "mean":
            return round(float(clean.mean()), 2)
        if fn == "max":
            return round(float(clean.max()), 2)
        if fn == "p95":
            return round(float(np.percentile(clean, 95)), 2)
        return None

    return {
        "batches": int(len(df)),
        "total_messages": total_messages,
        "valid_messages": valid_messages,
        "invalid_messages": invalid_messages,
        "error_rate_pct": error_rate_pct,
        "mean_throughput_msg_s": _safe_stat(df["throughput_msg_s"], "mean") or 0.0,
        "peak_throughput_msg_s": _safe_stat(df["throughput_msg_s"], "max") or 0.0,
        "mean_spark_processing_ms": _safe_stat(df["spark_processing_ms"], "mean") or 0.0,
        "p95_spark_processing_ms": _safe_stat(df["spark_processing_ms"], "p95") or 0.0,
        "mean_kafka_latency_ms": _safe_stat(df["kafka_latency_mean_ms"], "mean"),
        "mean_e2e_latency_ms": _safe_stat(df["e2e_latency_mean_ms"], "mean"),
        "p95_e2e_latency_ms": _safe_stat(df["e2e_latency_p95_ms"], "p95"),
        "max_rss_mb": _safe_stat(df["process_rss_mb"], "max"),
    }
