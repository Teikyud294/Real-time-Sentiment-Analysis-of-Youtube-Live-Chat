"""Tổng hợp raw metrics theo run; metric thiếu được đánh dấu unavailable."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from experiments.common.run_manager import append_csv, utc_now


def read_csv(path: Path) -> list[dict[str, str]]:
    """Đọc CSV nếu có; file chưa sinh ra trả danh sách rỗng."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile(values: list[float], fraction: float) -> float | None:
    """Tính percentile bằng nội suy tuyến tính trên toàn bộ sample."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def summarize_spark_batches(progress_path: Path, measurement_window: dict[str, str] | None,
                            failed_batch_ids: set[str] | None = None) -> dict[str, Any]:
    """Tóm tắt triggerExecution của các batch đo được trong measurement window."""
    if not progress_path.exists() or not measurement_window:
        return {"count": None, "boundary_count": None, "start_cohort_count": None}
    start = datetime.fromisoformat(measurement_window["start"])
    end = datetime.fromisoformat(measurement_window["end"])
    failed_batch_ids = failed_batch_ids or set()
    unique = {}
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") != "progress":
            continue
        progress = event.get("progress", {})
        identity = (progress.get("id"), progress.get("runId"), progress.get("batchId"))
        unique[identity] = progress
    latency, sizes, started_latency, boundary = [], [], [], 0
    for progress in unique.values():
        size = int(progress.get("numInputRows") or 0)
        durations = progress.get("durationMs", {})
        trigger_ms = durations.get("triggerExecution")
        batch_id = str(progress.get("batchId"))
        if size <= 0 or trigger_ms is None or batch_id in failed_batch_ids:
            continue
        batch_start = datetime.fromisoformat(progress["timestamp"].replace("Z", "+00:00"))
        batch_end = batch_start + timedelta(milliseconds=float(trigger_ms))
        if start <= batch_start < end:
            started_latency.append(float(trigger_ms))
        if start <= batch_start and batch_end <= end:
            latency.append(float(trigger_ms))
            sizes.append(size)
        elif batch_start < end and batch_end > start:
            boundary += 1
    result: dict[str, Any] = {"count": len(latency), "boundary_count": boundary,
                              "start_cohort_count": len(started_latency)}
    for name, values in (("trigger_execution_ms", latency),
                          ("batch_size", [float(value) for value in sizes]),
                          ("start_cohort_trigger_execution_ms", started_latency)):
        result[name + "_mean"] = statistics.mean(values) if values else None
        result[name + "_stddev"] = statistics.stdev(values) if len(values) > 1 else None
        result[name + "_p50"] = percentile(values, .50)
        result[name + "_p95"] = percentile(values, .95)
        result[name + "_p99"] = percentile(values, .99)
        result[name + "_min"] = min(values) if values else None
        result[name + "_max"] = max(values) if values else None
    return result


def progress_offsets(path: Path) -> dict[int, int]:
    """Đọc endOffset cuối của Kafka source từ raw Spark progress."""
    positions = {}
    if not path.exists():
        return positions
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    for index, line in enumerate(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not content.endswith("\n"):
                break
            raise
        if item.get("event") != "progress":
            continue
        for source in item["progress"].get("sources", []):
            raw = source.get("endOffset")
            if not raw:
                continue
            offsets = json.loads(raw) if isinstance(raw, str) else raw
            for partitions in offsets.values():
                for partition, offset in partitions.items():
                    positions[int(partition)] = int(offset)
    return positions


def kafka_latest(topic: str) -> dict[int, int]:
    """Lấy log-end offsets (next offsets) bằng Kafka CLI trong broker."""
    result = subprocess.run([
        "docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-get-offsets.sh",
        "--bootstrap-server", "localhost:9092", "--topic", topic,
    ], capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return {int(parts[1]): int(parts[2]) for line in result.stdout.splitlines()
            if (parts := line.rsplit(":", 2)) and len(parts) == 3}


def kafka_committed(topic: str, group: str) -> dict[int, int]:
    """Lấy committed next offsets của PostgreSQL consumer group."""
    result = subprocess.run([
        "docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-consumer-groups.sh",
        "--bootstrap-server", "localhost:9092", "--describe", "--group", group,
    ], capture_output=True, text=True, timeout=20)
    if result.returncode:
        if "does not exist" in result.stderr.lower():
            return {}
        raise RuntimeError(result.stderr)
    positions = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1] == topic and parts[2].isdigit():
            if parts[3].isdigit():
                positions[int(parts[2])] = int(parts[3])
    return positions


def sample_lag(run_path: Path, input_topic: str, output_topic: str,
               group: str) -> None:
    """Tách input lag theo Spark progress và output lag theo DB group."""
    input_processed = progress_offsets(run_path / "spark_progress.jsonl")
    input_latest = kafka_latest(input_topic)
    output_committed = kafka_committed(output_topic, group)
    output_latest = kafka_latest(output_topic)
    samples = (
        ("input", input_topic, input_latest, input_processed),
        ("output", output_topic, output_latest, output_committed),
    )
    write_lag_samples(run_path, samples)


def write_lag_samples(run_path: Path, samples: tuple) -> None:
    """Ghi offset từng partition từ một collector duy nhất và đánh dấu mẫu thiếu."""
    fields = ["run_id", "sampled_at", "lag_type", "topic", "partition",
              "latest_offset", "processed_offset", "lag", "status"]
    sampled_at = utc_now()
    for lag_type, topic, latest, processed in samples:
        for partition, latest_offset in latest.items():
            position = processed.get(partition)
            lag = latest_offset - position if position is not None else None
            row = {
                "run_id": run_path.name, "sampled_at": sampled_at,
                "lag_type": lag_type, "topic": topic, "partition": partition,
                "latest_offset": latest_offset, "processed_offset": position,
                "lag": lag, "status": (
                    "ok" if lag is not None and lag >= 0 else
                    "unavailable_offset" if lag is None else "invalid_negative_lag"
                ),
            }
            append_csv(run_path / "lag_metrics.csv", row, fields)


def sample_lag_client(run_path: Path, input_topic: str, output_topic: str,
                      group: str, consumer: Any, admin: Any) -> None:
    """Lấy offsets qua Kafka client trong Docker network để duy trì nhịp một giây."""
    from kafka import TopicPartition

    input_parts = [TopicPartition(input_topic, index) for index in
                   sorted(consumer.partitions_for_topic(input_topic) or [])]
    output_parts = [TopicPartition(output_topic, index) for index in
                    sorted(consumer.partitions_for_topic(output_topic) or [])]
    input_processed = progress_offsets(run_path / "spark_progress.jsonl")
    input_latest = {part.partition: value for part, value in
                    consumer.end_offsets(input_parts).items()}
    committed = admin.list_consumer_group_offsets(group, partitions=output_parts)
    output_done = {part.partition: value.offset for part, value in committed.items()
                   if value.offset >= 0}
    output_latest = {part.partition: value for part, value in
                     consumer.end_offsets(output_parts).items()}
    write_lag_samples(run_path, (
        ("input", input_topic, input_latest, input_processed),
        ("output", output_topic, output_latest, output_done),
    ))


def summarize(run_path: Path, persisted_ids: set[str] | None = None) -> dict[str, Any]:
    """Tính summary từ raw samples, không lấy trung bình percentile của batch."""
    metadata = json.loads((run_path / "metadata.json").read_text("utf-8"))
    producer = read_csv(run_path / "producer_metrics.csv")
    batches = read_csv(run_path / "batch_metrics.csv")
    database = read_csv(run_path / "database_metrics.csv")
    latency = read_csv(run_path / "latency_metrics.csv")
    lag = read_csv(run_path / "lag_metrics.csv")
    resources = read_csv(run_path / "resource_metrics.csv")
    errors = read_csv(run_path / "errors.csv")
    reconciliation = read_csv(run_path / "reconciliation.csv")
    if persisted_ids is None and reconciliation:
        persisted_ids = {row["message_id"] for row in reconciliation
                         if row["persisted"] == "1"}
    progress_path = run_path / "spark_progress.jsonl"
    progress = []
    if progress_path.exists():
        for line in progress_path.read_text("utf-8").splitlines():
            item = json.loads(line)
            if item.get("event") == "progress":
                progress.append(item["progress"])
    progress = list({item["batchId"]: item for item in progress}.values())
    failed_batch_ids = {row["batch_id"] for row in batches
                        if row.get("kafka_write_status") == "failed"}
    spark_batch = summarize_spark_batches(
        progress_path, metadata.get("measurement_window"), failed_batch_ids)
    completed_batches = list({row["batch_id"]: row for row in batches
                              if row["kafka_write_status"] == "completed"}.values())
    acknowledged = {
        row["message_id"] for row in producer if row["status"] == "acknowledged"
    }
    persisted = persisted_ids or set()
    valid_latency = [float(row["end_to_end_latency_ms"]) for row in latency
                     if row["measurement_status"] == "valid"]
    producer_elapsed = None
    if producer and producer[-1].get("acknowledged_at") and producer[0].get("attempted_at"):
        producer_elapsed = (
            datetime.fromisoformat(producer[-1]["acknowledged_at"]) -
            datetime.fromisoformat(producer[0]["attempted_at"])
        ).total_seconds()
    spark_duration = sum(float(row["batch_duration_ms"]) for row in completed_batches) / 1000
    db_duration = sum(float(row["database_transaction_ms"]) for row in database) / 1000
    batch_durations = [float(row["batch_duration_ms"]) for row in completed_batches]
    db_durations = [float(row["database_transaction_ms"]) for row in database]
    pipeline_elapsed = None
    if producer and producer[0].get("produced_at") and database:
        pipeline_elapsed = (
            datetime.fromisoformat(database[-1]["db_commit_observed_at"]) -
            datetime.fromisoformat(producer[0]["produced_at"])
        ).total_seconds()
    rows = []

    def add(name: str, value: Any, unit: str, denominator: str = "") -> None:
        """Thêm metric và trạng thái unavailable khi không có bằng chứng đo."""
        rows.append({"metric": name, "value": value, "unit": unit,
                     "denominator": denominator,
                     "status": "ok" if value is not None else "unavailable"})

    attempted = len(producer)
    failed = sum(r["status"] == "failed" for r in producer)
    spark_input = sum(int(r["input_count"]) for r in completed_batches if r["input_count"])
    spark_output = sum(int(r["output_count"]) for r in completed_batches if r["output_count"])
    invalid = sum(int(r["invalid_input_count"]) for r in completed_batches)
    processing_failed = sum(1 for row in batches if row["kafka_write_status"] == "failed")
    inserted = sum(int(r["inserted_count"]) for r in database)
    duplicates = sum(int(r["duplicate_count"]) for r in database)
    rejected = sum(int(r["rejected_count"]) for r in database)
    db_failed = sum(int(r["failed_count"]) for r in database)
    db_failed_polls = sum(row["stage"] == "database_consumer" for row in errors)
    add("producer_attempted", attempted if producer else None, "messages")
    add("producer_acknowledged", len(acknowledged) if producer else None, "unique_messages")
    add("producer_failed", failed if producer else None, "messages")
    add("spark_input_rows", spark_input if completed_batches else None, "rows")
    add("spark_valid_rows", spark_output if completed_batches else None, "rows")
    add("spark_invalid_rows", invalid if completed_batches else None, "rows")
    add("spark_output_rows", spark_output if completed_batches else None, "rows")
    add("spark_failed_batches", processing_failed if batches else None, "attempts")
    add("database_received", sum(int(r["received_count"]) for r in database) if database else None, "rows")
    add("database_inserted", inserted if database else None, "rows")
    add("database_duplicates", duplicates if database else None, "attempts")
    add("database_rejected", rejected if database else None, "rows")
    add("database_failed", db_failed if database else None, "rows")
    add("database_failed_poll_attempts", db_failed_polls if database or errors else None,
        "attempts")
    add("persisted_unique", len(persisted) if persisted_ids is not None else None, "messages")
    add("expected_valid", metadata.get("total_valid_messages"), "messages", "configured workload")
    add("expected_invalid", metadata.get("expected_invalid_messages"), "messages", "configured workload")
    add("expected_duplicates", metadata.get("expected_duplicate_attempts"), "attempts", "configured workload")
    add("unexpected_outputs", sum(row["output"] == "1" and row["acknowledged"] == "0"
                                  for row in reconciliation) if reconciliation else None,
        "messages", "output identities absent from producer acknowledgements")
    add("missing_valid", len(acknowledged - persisted) if persisted_ids is not None else None,
        "messages", "acknowledged unique valid messages after drain")
    add("producer_acknowledged_rate", len(acknowledged) / producer_elapsed
        if producer_elapsed and producer_elapsed > 0 else None, "messages/second", "producer send interval")
    add("target_offered_rate", metadata.get("target_rate_messages_per_second"),
        "messages/second", "configured target")
    measurement_start = None
    measurement_end = None
    window = metadata.get("measurement_window")
    if window and window.get("start") and window.get("end"):
        measurement_start = datetime.fromisoformat(window["start"])
        measurement_end = datetime.fromisoformat(window["end"])
    elif producer and producer[0].get("produced_at") and producer[-1].get("produced_at"):
        measurement_start = (datetime.fromisoformat(producer[0]["produced_at"]) +
                             timedelta(seconds=metadata.get("warmup_seconds", 0)))
        measurement_end = min(
            measurement_start + timedelta(seconds=metadata.get("measurement_seconds", 0)),
            datetime.fromisoformat(producer[-1]["produced_at"]),
        )
    if measurement_start and measurement_end > measurement_start:
        measured_seconds = (measurement_end - measurement_start).total_seconds()
        measured_attempts = [row for row in producer
                             if row.get("phase") == "measurement" and
                             measurement_start <= datetime.fromisoformat(row["produced_at"]) < measurement_end]
        measured_acks = sum(
            row["status"] == "acknowledged" and
            measurement_start <= datetime.fromisoformat(row["produced_at"]) < measurement_end
            for row in producer
        )
        add("producer_measurement_acknowledged_count", measured_acks,
            "messages", "measurement cohort Kafka acknowledgements")
        add("producer_measurement_offered_rate",
            len(measured_attempts) / measured_seconds if measured_attempts else None,
            "messages/second", "measurement cohort attempted / configured window")
        add("producer_measurement_acknowledged_rate", measured_acks / measured_seconds,
            "messages/second", "acknowledged produced within measurement window")
        measured_batch_input = sum(int(row["input_count"]) for row in completed_batches
                                   if row["input_count"] and row.get("recorded_at") and measurement_start <=
                                   datetime.fromisoformat(row["recorded_at"]) < measurement_end)
        measured_batch_output = sum(int(row["output_count"]) for row in completed_batches
                                    if row["output_count"] and row.get("recorded_at") and measurement_start <=
                                    datetime.fromisoformat(row["recorded_at"]) < measurement_end)
        add("spark_measurement_input_rate", measured_batch_input / measured_seconds
            if batches else None, "messages/second", "Spark batches completed in measurement window")
        add("spark_measurement_processing_rate", measured_batch_output / measured_seconds
            if batches else None, "messages/second", "Spark outputs completed in measurement window")
        completed_in_window = sum(
            measurement_start <= datetime.fromisoformat(row["db_commit_observed_at"]) < measurement_end
            for row in latency if row.get("db_commit_observed_at")
        )
        add("database_measurement_completion_rate", completed_in_window / measured_seconds
            if latency else None, "messages/second", "unique DB commits within measurement window")
        # Chỉ nhận message được phát trong cửa sổ đo; completion có thể nằm ở drain.
        cohort_ids = {row["message_id"] for row in producer
                      if row["status"] == "acknowledged" and row.get("phase") == "measurement"
                      and measurement_start <= datetime.fromisoformat(row["produced_at"])
                      < measurement_end}
        cohort_latency = [float(row["end_to_end_latency_ms"]) for row in latency
                          if row.get("message_id") in cohort_ids and row["measurement_status"] == "valid"]
        add("measurement_latency_sample_count", len(cohort_latency), "samples")
        for name, value in (
            ("mean", statistics.mean(cohort_latency) if cohort_latency else None),
            ("p50", percentile(cohort_latency, .5)),
            ("p95", percentile(cohort_latency, .95)),
            ("p99", percentile(cohort_latency, .99)),
            ("max", max(cohort_latency) if cohort_latency else None),
        ):
            add("measurement_latency_" + name, value, "ms",
                "acknowledged measurement cohort, including drain completions")
    else:
        add("producer_measurement_acknowledged_count", None, "messages")
        add("producer_measurement_offered_rate", None, "messages/second")
        add("producer_measurement_acknowledged_rate", None, "messages/second")
    drain_seconds = None
    if producer and database and producer[-1].get("acknowledged_at"):
        drain_seconds = (
            datetime.fromisoformat(database[-1]["db_commit_observed_at"]) -
            datetime.fromisoformat(producer[-1]["acknowledged_at"])
        ).total_seconds()
    add("drain_duration", metadata.get("drain_duration_seconds", drain_seconds),
        "seconds", "measurement end to final completion or timeout")
    add("spark_input_rate", spark_input / spark_duration if spark_duration > 0 else None,
        "messages/second", "completed batch wall durations")
    add("spark_processing_rate", spark_output / spark_duration if spark_duration > 0 else None,
        "messages/second", "completed batch wall durations")
    add("database_unique_completion_rate", inserted / pipeline_elapsed
        if pipeline_elapsed and pipeline_elapsed > 0 else None,
        "messages/second", "first produced to last DB commit; full pipeline run")
    add("database_transaction_active_rate", inserted / db_duration if db_duration > 0 else None,
        "messages/second", "database transaction durations only")
    add("spark_batch_duration_mean", statistics.mean(batch_durations)
        if batch_durations else None, "ms", "completed batch wall durations")
    add("spark_batch_duration_p95", percentile(batch_durations, .95),
        "ms", "completed batch wall durations")
    add("spark_trigger_execution_batch_count", spark_batch.get("count"), "batches",
        "non-empty batches started and completed inside measurement window")
    add("spark_trigger_execution_boundary_batch_count", spark_batch.get("boundary_count"),
        "batches", "non-empty measurement-overlapping batches excluded from primary stats")
    add("spark_trigger_execution_start_cohort_count", spark_batch.get("start_cohort_count"),
        "batches", "non-empty batches started inside measurement window, including boundary batches")
    for suffix in ("mean", "stddev", "p50", "p95", "p99", "min", "max"):
        add("spark_trigger_execution_" + suffix,
            spark_batch.get("trigger_execution_ms_" + suffix), "ms/batch",
            "triggerExecution; non-empty batches fully inside measurement window")
        add("spark_trigger_execution_start_cohort_" + suffix,
            spark_batch.get("start_cohort_trigger_execution_ms_" + suffix), "ms/batch",
            "batch-start cohort; includes batches completing during drain")
        add("spark_batch_size_" + suffix, spark_batch.get("batch_size_" + suffix),
            "messages/batch", "same fully-contained measurement batches")
    app_batch_durations = [float(row["batch_duration_ms"]) for row in completed_batches
                           if measurement_start and measurement_end and
                           int(row.get("input_count") or 0) > 0 and row.get("recorded_at")
                           and measurement_start <= datetime.fromisoformat(row["recorded_at"])
                           < measurement_end]
    add("application_batch_measurement_count",
        len(app_batch_durations) if measurement_start and measurement_end else None, "batches",
        "completed process_batch calls with non-empty input inside measurement window")
    for suffix, value in (("mean", statistics.mean(app_batch_durations) if app_batch_durations else None),
                          ("stddev", statistics.stdev(app_batch_durations) if len(app_batch_durations) > 1 else None),
                          ("p50", percentile(app_batch_durations, .5)),
                          ("p95", percentile(app_batch_durations, .95)),
                          ("p99", percentile(app_batch_durations, .99))):
        add("application_batch_duration_" + suffix, value, "ms/batch",
            "batch_metrics.batch_duration_ms; non-empty completed batches in measurement window")
    add("database_transaction_duration_mean", statistics.mean(db_durations)
        if db_durations else None, "ms", "committed database transactions")
    add("database_transaction_duration_p95", percentile(db_durations, .95),
        "ms", "committed database transactions")
    add("spark_amortized_processing_cost", sum(batch_durations) / spark_output
        if spark_output else None, "ms/message", "batch wall time / completed outputs; not message latency")
    add("spark_progress_input_rows", sum(int(item["numInputRows"]) for item in progress)
        if progress else None, "rows", "unique Spark batch progress events")
    add("producer_error_rate", failed / attempted if attempted else None,
        "fraction", "producer attempts")
    add("processing_error_rate", processing_failed / len(batches) if batches else None,
        "fraction", "Spark batch attempts")
    add("invalid_input_rate", invalid / spark_input if spark_input else None,
        "fraction", "completed Spark input rows")
    add("database_error_rate", db_failed_polls / (len(database) + db_failed_polls)
        if database or db_failed_polls else None,
        "fraction", "database poll attempts")
    add("message_loss_rate", len(acknowledged - persisted) / len(acknowledged)
        if persisted_ids is not None and acknowledged else None,
        "fraction", "acknowledged unique valid messages after drain")
    for name, value in (
        ("mean", statistics.mean(valid_latency) if valid_latency else None),
        ("p50", percentile(valid_latency, .5)),
        ("p95", percentile(valid_latency, .95)),
        ("p99", percentile(valid_latency, .99)),
        ("max", max(valid_latency) if valid_latency else None),
        ("stddev", statistics.pstdev(valid_latency) if valid_latency else None),
    ):
        add("end_to_end_latency_" + name, value, "ms", "valid inserted latency samples")
    add("latency_sample_count", len(valid_latency), "samples")
    add("latency_missing_count", max(0, len(persisted) - len(latency))
        if persisted_ids is not None else None, "events", "persisted unique messages")
    for lag_type in ("input", "output"):
        snapshots: dict[str, list[int]] = {}
        measured_snapshots: dict[str, list[int]] = {}
        for row in lag:
            if row["lag_type"] == lag_type and row["status"] == "ok":
                snapshots.setdefault(row["sampled_at"], []).append(int(row["lag"]))
                if (measurement_start is not None and measurement_end is not None and
                        measurement_start <= datetime.fromisoformat(row["sampled_at"]) < measurement_end):
                    measured_snapshots.setdefault(row["sampled_at"], []).append(int(row["lag"]))
        values = [sum(parts) for parts in snapshots.values()]
        measured_values = [sum(parts) for parts in measured_snapshots.values()]
        add(lag_type + "_lag_sample_count", len(values) if lag else None, "samples")
        add(lag_type + "_lag_unavailable_count",
            sum(r["status"] != "ok" for r in lag if r["lag_type"] == lag_type)
            if lag else None, "partition samples")
        add(lag_type + "_lag_mean", statistics.mean(values) if values else None, "messages")
        add(lag_type + "_lag_p95", percentile(values, .95), "messages")
        add(lag_type + "_lag_max", max(values) if values else None, "messages")
        add(lag_type + "_lag_final", values[-1] if values else None, "messages")
        add(lag_type + "_lag_measurement_peak", max(measured_values)
            if measured_values else None, "messages", "observed measurement window samples")
    for service in sorted({r["service_name"] for r in resources}):
        for name, column in (("cpu", "cpu_percent_docker"), ("memory", "memory_usage_mib")):
            values = [float(r[column]) for r in resources if r["status"] == "ok"
                      and r["service_name"] == service and r[column]]
            measured = [float(r[column]) for r in resources if r["status"] == "ok"
                        and r["service_name"] == service and r[column]
                        and measurement_start is not None and measurement_end is not None
                        and measurement_start <= datetime.fromisoformat(r["sampled_at"]) <= measurement_end]
            unit = "% Docker" if name == "cpu" else "MiB"
            add(service + "_" + name + "_mean", statistics.mean(values) if values else None,
                unit, "full run Docker stats samples")
            add(service + "_" + name + "_p95", percentile(values, .95), unit,
                "full run Docker stats samples")
            add(service + "_" + name + "_max", max(values) if values else None, unit,
                "full run Docker stats samples")
            add(service + "_" + name + "_measurement_mean",
                statistics.mean(measured) if measured else None, unit,
                "producer measurement window Docker stats samples")
            add(service + "_" + name + "_measurement_p95",
                percentile(measured, .95), unit,
                "producer measurement window Docker stats samples")
            add(service + "_" + name + "_measurement_max",
                max(measured) if measured else None, unit,
                "producer measurement window Docker stats samples")
    with (run_path / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {row["metric"]: row["value"] for row in rows}


def main() -> None:
    """Lấy mẫu lag hoặc tổng hợp run từ các file raw đã ghi."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-path", type=Path, required=True)
    parser.add_argument("--input-topic")
    parser.add_argument("--output-topic")
    parser.add_argument("--group")
    parser.add_argument("--lag-seconds", type=float, default=0)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--bootstrap", help="Kafka bootstrap trong Docker network")
    args = parser.parse_args()
    if args.lag_seconds:
        if not all((args.input_topic, args.output_topic, args.group)):
            parser.error("Lag sampling requires both topics and group")
        deadline = time.monotonic() + args.lag_seconds
        consumer = admin = None
        try:
            if args.bootstrap:
                from kafka import KafkaAdminClient, KafkaConsumer

                consumer = KafkaConsumer(bootstrap_servers=args.bootstrap,
                                         group_id=None, enable_auto_commit=False)
                admin = KafkaAdminClient(bootstrap_servers=args.bootstrap)
            next_sample = time.monotonic()
            while time.monotonic() < deadline:
                if consumer is None:
                    sample_lag(args.run_path, args.input_topic, args.output_topic, args.group)
                else:
                    sample_lag_client(args.run_path, args.input_topic,
                                      args.output_topic, args.group, consumer, admin)
                next_sample += args.interval
                time.sleep(max(0, min(next_sample, deadline) - time.monotonic()))
        finally:
            if consumer is not None:
                consumer.close()
            if admin is not None:
                admin.close()
    else:
        print(json.dumps(summarize(args.run_path), ensure_ascii=False))


if __name__ == "__main__":
    main()
