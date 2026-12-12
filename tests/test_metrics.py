"""Kiểm thử phép tổng hợp và smoke metrics nếu chạy trực tiếp."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test_streaming import consume_output, kafka_cli

from experiments.common.metrics_collector import (
    percentile, progress_offsets, read_csv, sample_lag, summarize,
    summarize_spark_batches,
)
from experiments.common.replay_producer import smoke_messages
from experiments.common.resource_monitor import memory_mib
from experiments.common.run_manager import (
    append_csv, append_jsonl, create_run, finish_run, update_run,
    worker_cache_summary,
)



def test_percentile_and_units() -> None:
    """P95 dùng toàn bộ samples; memory đổi về MiB đúng đơn vị."""
    assert percentile([1, 2, 3, 4, 5], .5) == 3
    assert percentile([1, 2, 3, 4, 5], .95) == 4.8
    assert percentile([], .5) is None
    assert memory_mib("1GiB") == 1024
    assert memory_mib("512MiB") == 512


def test_seeded_workload_preserves_text_across_runs() -> None:
    """Seed cố định tạo cùng thứ tự raw text, chỉ run_id thay đổi identity."""
    first = smoke_messages(9, "first", seed=7)
    second = smoke_messages(9, "second", seed=7)
    assert [(row["domain"], row["message"]) for row in first] == [
        (row["domain"], row["message"]) for row in second]
    assert {row["message_id"] for row in first}.isdisjoint(
        row["message_id"] for row in second)


def test_output_lag_samples_committed_before_latest(tmp_path: Path, monkeypatch) -> None:
    """Tránh lag âm giả khi DB consumer tiến lên trong lúc lấy Kafka offsets."""
    calls = []

    def latest(topic: str) -> dict[int, int]:
        """Giả lập log-end tăng sau lần đọc committed offset."""
        calls.append(f"latest:{topic}")
        return {0: 11 if topic == "output" else 2}

    def committed(topic: str, group: str) -> dict[int, int]:
        """Ghi nhận thứ tự đọc committed offset của consumer group."""
        calls.append(f"committed:{topic}")
        return {0: 10}

    monkeypatch.setattr("experiments.common.metrics_collector.kafka_latest", latest)
    monkeypatch.setattr("experiments.common.metrics_collector.kafka_committed", committed)
    monkeypatch.setattr("experiments.common.metrics_collector.progress_offsets",
                        lambda path: {0: 1})
    run = create_run(tmp_path, "lag-run", {})
    sample_lag(run, "input", "output", "group")
    assert calls == ["latest:input", "committed:output", "latest:output"]
    output = [row for row in read_csv(run / "lag_metrics.csv")
              if row["lag_type"] == "output"]
    assert output[0]["lag"] == "1"


def test_worker_cache_summary(tmp_path: Path) -> None:
    """Phân biệt reuse PID với số lần nạp model trong cùng worker."""
    run = create_run(tmp_path, "worker-run", {})
    path = run / "worker_events/17.jsonl"
    for event, batch in (("model_load", None), ("preprocessing_load", None),
                         ("partition", 1), ("partition", 2)):
        append_jsonl(path, {"event": event, "worker_pid": 17, "batch_id": batch})
    summary = worker_cache_summary(run)
    assert summary["model_load_count"] == 1
    assert summary["preprocessing_load_count"] == 1
    assert summary["reused_worker_count"] == 1
    assert summary["model_reload_within_worker"] is False


def test_progress_offsets(tmp_path: Path) -> None:
    """Đọc next offsets từng partition từ raw Spark progress."""
    path = tmp_path / "spark_progress.jsonl"
    path.write_text(json.dumps({
        "event": "progress", "progress": {"sources": [{
            "endOffset": '{"topic":{"0":11,"1":7}}',
        }]},
    }) + "\n", encoding="utf-8")
    assert progress_offsets(path) == {0: 11, 1: 7}
    path.write_text(path.read_text("utf-8") + '{"event": "progress"', encoding="utf-8")
    assert progress_offsets(path) == {0: 11, 1: 7}


def test_spark_batch_latency_filters_empty_duplicate_and_boundary_batches(tmp_path: Path) -> None:
    """Chỉ thống kê batch non-empty nằm trọn trong cửa sổ đo và bỏ event trùng."""
    path = tmp_path / "spark_progress.jsonl"
    window = {"start": "2026-01-01T00:00:00+00:00",
              "end": "2026-01-01T00:00:10+00:00"}
    def event(batch_id: int, timestamp: str, size: int, latency: int) -> dict:
        """Tạo progress event nhỏ, đúng schema Spark Query Progress."""
        return {"event": "progress", "progress": {
            "id": "query-1", "runId": "run-1", "batchId": batch_id,
            "timestamp": timestamp, "numInputRows": size,
            "durationMs": {"triggerExecution": latency},
        }}
    events = [
        event(0, "2026-01-01T00:00:00+00:00", 10, 1000),
        event(1, "2026-01-01T00:00:03+00:00", 20, 3000),
        event(1, "2026-01-01T00:00:03+00:00", 20, 3000),
        event(2, "2026-01-01T00:00:04+00:00", 0, 500),
        event(3, "2025-12-31T23:59:59+00:00", 5, 2000),
        event(4, "2026-01-01T00:00:09+00:00", 8, 2000),
        event(5, "2026-01-01T00:00:05+00:00", 9, 1500),
    ]
    path.write_text("".join(json.dumps(item) + "\n" for item in events), encoding="utf-8")
    result = summarize_spark_batches(path, window, {"5"})
    assert result["count"] == 2
    assert result["boundary_count"] == 2
    assert result["start_cohort_count"] == 3
    assert result["trigger_execution_ms_mean"] == 2000
    assert result["trigger_execution_ms_p50"] == 2000
    assert result["batch_size_mean"] == 15


def test_reconciliation_and_latency(tmp_path: Path) -> None:
    """Không tính duplicate thành completion và không giả latency khi thiếu."""
    run = create_run(tmp_path, "unit-run", {"experiment_name": "unit"})
    producer_fields = ["message_id", "status"]
    for message in ("a", "b", "c"):
        append_csv(run / "producer_metrics.csv", {
            "message_id": message, "status": "acknowledged",
        }, producer_fields)
    for value in (10, 20, 30, 40, 50):
        append_csv(run / "latency_metrics.csv", {
            "measurement_status": "valid", "end_to_end_latency_ms": value,
        }, ["measurement_status", "end_to_end_latency_ms"])
    append_csv(run / "latency_metrics.csv", {
        "measurement_status": "unavailable_missing_produced_at",
        "end_to_end_latency_ms": "",
    }, ["measurement_status", "end_to_end_latency_ms"])
    append_csv(run / "database_metrics.csv", {
        "received_count": 3, "inserted_count": 2, "duplicate_count": 1,
        "rejected_count": 0, "failed_count": 0, "database_transaction_ms": 2,
    }, ["received_count", "inserted_count", "duplicate_count",
        "rejected_count", "failed_count", "database_transaction_ms"])
    result = summarize(run, {"a", "b"})
    assert result["persisted_unique"] == 2
    assert result["missing_valid"] == 1
    assert result["database_duplicates"] == 1
    assert result["end_to_end_latency_p95"] == 48
    assert result["latency_sample_count"] == 5
    assert result["input_lag_mean"] is None
    finish_run(run, "incomplete")
    assert json.loads((run / "metadata.json").read_text("utf-8"))["status"] == "incomplete"


def test_rate_lag_and_resource_summary(tmp_path: Path) -> None:
    """Kiểm tra mẫu nhiều partition, throughput và tài nguyên với kết quả biết trước."""
    run = create_run(tmp_path, "known-run", {
        "target_rate_messages_per_second": 10, "warmup_seconds": 0,
        "measurement_seconds": 2,
    })
    for index in range(3):
        instant = f"2026-01-01T00:00:0{index}+00:00"
        sample = {"message_id": str(index), "status": "acknowledged",
                  "attempted_at": instant, "produced_at": instant,
                  "acknowledged_at": instant}
        append_csv(run / "producer_metrics.csv", sample, list(sample))
    batch = {"batch_id": 0, "kafka_write_status": "completed", "input_count": 3,
             "output_count": 2, "invalid_input_count": 1, "batch_duration_ms": 1000}
    append_csv(run / "batch_metrics.csv", batch, list(batch))
    db = {"received_count": 2, "inserted_count": 2, "duplicate_count": 0,
          "rejected_count": 0, "failed_count": 0, "database_transaction_ms": 1000,
          "db_commit_observed_at": "2026-01-01T00:00:04+00:00"}
    append_csv(run / "database_metrics.csv", db, list(db))
    for instant, partition, lag in (("2026-01-01T00:00:00+00:00", 0, 5),
                                    ("2026-01-01T00:00:00+00:00", 1, 7),
                                    ("2026-01-01T00:00:02+00:00", 0, 0),
                                    ("2026-01-01T00:00:02+00:00", 1, 0)):
        sample = {"lag_type": "input", "sampled_at": instant,
                  "partition": partition, "lag": lag, "status": "ok"}
        append_csv(run / "lag_metrics.csv", sample, list(sample))
    for index, cpu in enumerate((10, 30)):
        sample = {"service_name": "spark-sentiment", "status": "ok",
                  "cpu_percent_docker": cpu, "memory_usage_mib": cpu * 2,
                  "sampled_at": f"2026-01-01T00:00:0{index}+00:00"}
        append_csv(run / "resource_metrics.csv", sample, list(sample))
    summary = summarize(run, {"0", "1"})
    assert summary["producer_acknowledged_rate"] == 1.5
    assert summary["spark_input_rate"] == 3
    assert summary["spark_processing_rate"] == 2
    assert summary["spark_batch_duration_mean"] == 1000
    assert summary["spark_amortized_processing_cost"] == 500
    assert summary["database_unique_completion_rate"] == .5
    assert summary["input_lag_mean"] == 6
    assert summary["input_lag_final"] == 0
    assert summary["spark-sentiment_cpu_mean"] == 20
    assert summary["spark-sentiment_memory_max"] == 60


def test_measurement_cohort_includes_drain_latency(tmp_path: Path) -> None:
    """Cửa sổ throughput chỉ lấy completion đúng giờ, latency giữ cả mẫu drain."""
    run = create_run(tmp_path, "window-run", {"measurement_seconds": 2})
    update_run(run, {"measurement_window": {
        "start": "2026-01-01T00:00:00+00:00",
        "end": "2026-01-01T00:00:02+00:00",
    }})
    for message_id, phase, instant in (
        ("warm", "warmup", "2025-12-31T23:59:59+00:00"),
        ("a", "measurement", "2026-01-01T00:00:00+00:00"),
        ("b", "measurement", "2026-01-01T00:00:01+00:00"),
        ("late", "measurement", "2026-01-01T00:00:02+00:00"),
    ):
        row = {"message_id": message_id, "phase": phase,
               "status": "acknowledged", "attempted_at": instant,
               "produced_at": instant, "acknowledged_at": instant}
        append_csv(run / "producer_metrics.csv", row, list(row))
    for message_id, committed, latency_ms in (
        ("warm", "2025-12-31T23:59:59.500000+00:00", 500),
        ("a", "2026-01-01T00:00:01+00:00", 1000),
        ("b", "2026-01-01T00:00:03+00:00", 2000),
        ("late", "2026-01-01T00:00:04+00:00", 3000),
    ):
        row = {"message_id": message_id, "measurement_status": "valid",
               "db_commit_observed_at": committed,
               "end_to_end_latency_ms": latency_ms}
        append_csv(run / "latency_metrics.csv", row, list(row))
    summary = summarize(run, {"warm", "a", "b", "late"})
    assert summary["producer_measurement_offered_rate"] == 1
    assert summary["producer_measurement_acknowledged_count"] == 2
    assert summary["producer_measurement_acknowledged_rate"] == 1
    assert summary["database_measurement_completion_rate"] == .5
    assert summary["measurement_latency_sample_count"] == 2
    assert summary["measurement_latency_p95"] == 1950
    assert summary["measurement_latency_max"] == 2000


def run_container(service: str, arguments: list[str], timeout: int,
                  container_name: str | None = None) -> str:
    """Chạy một công đoạn smoke trong Docker network và báo lỗi khi công đoạn thất bại."""
    profile = "streaming" if service == "spark-sentiment" else "database"
    command = ["docker", "compose", "--profile", profile, "run", "--rm", "-T",
               "--no-deps"]
    if container_name:
        command.extend(["--name", container_name])
    result = subprocess.run(
        [*command, service, "python", "-m", *arguments],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(f"{service} failed: {result.stderr[-4000:]}")
    return result.stdout + result.stderr


def smoke_main() -> None:
    """Đo trên Kafka và PostgreSQL thật với topic, schema, checkpoint và run riêng."""
    settings = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text("utf-8"))
    streaming = yaml.safe_load((ROOT / "configs/streaming.yaml").read_text("utf-8"))
    database = yaml.safe_load((ROOT / "configs/database.yaml").read_text("utf-8"))
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
    manifest = json.loads((ROOT / "models/deployment/manifest.json").read_text("utf-8"))
    smoke = settings["smoke"]
    instrumentation = settings["instrumentation"]
    suffix = uuid.uuid4().hex[:12]
    run_id = f"metrics-{suffix}"
    input_topic = f"metrics-input-{suffix}"
    output_topic = f"metrics-output-{suffix}"
    schema = f"metrics_smoke_{suffix}"
    group = f"metrics-db-{suffix}"
    config_path = ROOT / "configs" / f"database-metrics-{suffix}.yaml"
    selected_model = manifest["models"][smoke["model_name"]]
    artifact_path = ROOT / "models/deployment" / selected_model["path"] / "model.joblib"
    metadata = {
        "experiment_name": smoke["experiment_name"],
        "model_name": smoke["model_name"],
        "model_version": selected_model["run_id"],
        "artifact_identifier": str(artifact_path.relative_to(ROOT)).replace("\\", "/"),
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "source_identifier": "generated_metrics_smoke",
        "domains": ["esports", "football", "music"],
        "target_rate_messages_per_second": smoke["target_rate_messages_per_second"],
        "total_valid_messages": smoke["valid_messages"],
        "expected_invalid_messages": smoke["invalid_messages"],
        "expected_duplicate_attempts": smoke["duplicate_attempts"],
        "kafka_partitions": 3,
        "input_topic": input_topic, "output_topic": output_topic,
        "database_schema": schema, "database_group": group,
        "spark_master": streaming["spark"]["master"],
        "spark_trigger_interval": streaming["spark"]["trigger_interval"],
        "maximum_offsets_per_trigger": streaming["kafka"]["max_offsets_per_trigger"],
        "inference_batch_size": streaming["inference"]["batch_size"],
        "database_consumer_batch_size": database["kafka"]["batch_size"],
        "runtime_image": os.environ.get("SPARK_IMAGE", "ytblc-spark-ml:3.5.6-v1"),
        "dependency_versions": [line.strip() for line in
                                (ROOT / "requirements.txt").read_text("utf-8").splitlines()
                                if line.startswith(("pyspark==", "kafka-python==", "psycopg"))],
        "container_limits": {
            name: {"cpus": compose["services"][name].get("cpus"),
                   "memory": compose["services"][name].get("mem_limit")}
            for name in ("kafka", "spark-sentiment", "postgres-consumer", "postgres")
        },
        "warmup_seconds": instrumentation["warmup_seconds"],
        "measurement_seconds": instrumentation["measurement_seconds"],
        "drain_timeout_seconds": instrumentation["drain_timeout_seconds"],
        "sample_interval_seconds": instrumentation["sample_interval_seconds"],
        "instrumentation_mode": "detailed",
    }
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True)
    metadata["git_commit"] = git.stdout.strip() if git.returncode == 0 else None
    run_path = create_run(ROOT / instrumentation["output_root"], run_id, metadata)
    (run_path / "errors.csv").write_text(
        "run_id,recorded_at,stage,reason,error_type\n", encoding="utf-8")
    monitor = None
    lag_monitor = None
    try:
        for topic in (input_topic, output_topic):
            result = kafka_cli(
                "/opt/kafka/bin/kafka-topics.sh", "--bootstrap-server",
                "localhost:9092", "--create", "--topic", topic,
                "--partitions", "3", "--replication-factor", "1",
            )
            if result.returncode:
                raise RuntimeError(result.stderr)
        database["kafka"].update({"topic": output_topic, "group_id": group})
        database["database"]["schema"] = schema
        config_path.write_text(yaml.safe_dump(database), encoding="utf-8")
        monitor = subprocess.Popen(
            [sys.executable, "-m", "experiments.common.resource_monitor",
             "--run-path", str(run_path), "--seconds", "180", "--interval",
             str(instrumentation["sample_interval_seconds"])],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        lag_monitor = subprocess.Popen(
            [sys.executable, "-m", "experiments.common.metrics_collector",
             "--run-path", str(run_path), "--input-topic", input_topic,
             "--output-topic", output_topic, "--group", group,
             "--lag-seconds", "180", "--interval",
             str(instrumentation["sample_interval_seconds"])],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        producer_log = run_container("postgres-consumer", [
            "experiments.common.replay_producer", "--run-id", run_id,
            "--topic", input_topic, "--rate",
            str(smoke["target_rate_messages_per_second"]), "--count",
            str(smoke["valid_messages"]),
        ], 120, f"metrics-producer-{suffix}")
        producer_result = next(
            json.loads(line) for line in producer_log.splitlines()
            if line.startswith('{"loaded":')
        )
        if producer_result["acknowledged"] != smoke["valid_messages"]:
            raise AssertionError(producer_result)
        from experiments.common.replay_producer import smoke_messages
        invalid = smoke_messages(smoke["invalid_messages"], run_id)
        invalid[0]["domain"] = "unknown"
        invalid[1]["message"] = "   "
        invalid[2].pop("video_id")
        sent = kafka_cli(
            "/opt/kafka/bin/kafka-console-producer.sh", "--bootstrap-server",
            "localhost:9092", "--topic", input_topic,
            input_text="\n".join(json.dumps(row, ensure_ascii=False) for row in invalid) + "\n",
        )
        if sent.returncode:
            raise RuntimeError(sent.stderr)
        run_container("spark-sentiment", [
            "src.streaming.spark_consumer", "--input-topic", input_topic,
            "--output-topic", output_topic, "--checkpoint",
            f"checkpoints/spark_streaming/{run_id}", "--available-now",
            "--run-id", run_id, "--metrics-mode", "detailed",
        ], 300 + int(instrumentation["drain_timeout_seconds"]), f"metrics-spark-{suffix}")
        outputs = consume_output(output_topic, smoke["valid_messages"])
        assert len(outputs) == smoke["valid_messages"], len(outputs)
        assert all(row["run_id"] == run_id for row in outputs)
        duplicates = outputs[:smoke["duplicate_attempts"]]
        sent = kafka_cli(
            "/opt/kafka/bin/kafka-console-producer.sh", "--bootstrap-server",
            "localhost:9092", "--topic", output_topic,
            "--property", "parse.key=true", "--property", "key.separator=|",
            input_text="\n".join(row["output_id"] + "|" + json.dumps(row, ensure_ascii=False)
                                 for row in duplicates) + "\n",
        )
        if sent.returncode:
            raise RuntimeError(sent.stderr)
        run_container("postgres-consumer", [
            "src.database.consumer", "--config", f"/app/configs/{config_path.name}",
            "--once", "--run-id", run_id,
        ], 60 + int(instrumentation["drain_timeout_seconds"]), f"metrics-db-{suffix}")
        from experiments.common.metrics_collector import sample_lag
        lag_monitor.terminate()
        lag_monitor.wait(timeout=10)
        sample_lag(run_path, input_topic, output_topic, group)
        monitor.terminate()
        monitor.wait(timeout=10)
        credentials = dotenv_values(ROOT / ".env")
        query = ("SELECT coalesce(json_agg(message_id), '[]'::json) "
                 f"FROM {schema}.sentiment_predictions WHERE run_id = '{run_id}'")
        result = subprocess.run([
            "docker", "exec", "ytblc-postgres", "psql", "-U",
            credentials["POSTGRES_USER"], "-d", credentials["POSTGRES_DB"],
            "-tAc", query,
        ], capture_output=True, text=True, encoding="utf-8", timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr)
        persisted = set(json.loads(result.stdout.strip()))
        with (run_path / "producer_metrics.csv").open(encoding="utf-8", newline="") as stream:
            producer_rows = list(csv.DictReader(stream))
        acknowledged = {row["message_id"] for row in producer_rows
                        if row["status"] == "acknowledged"}
        output_ids = {row["message_id"] for row in outputs}
        for message_id in sorted(acknowledged | output_ids | persisted):
            sample = {
                "run_id": run_id, "message_id": message_id,
                "acknowledged": int(message_id in acknowledged),
                "output": int(message_id in output_ids),
                "persisted": int(message_id in persisted),
            }
            append_csv(run_path / "reconciliation.csv", sample, list(sample))
        summary = summarize(run_path, persisted)
        assert summary["missing_valid"] == 0, summary
        assert summary["database_duplicates"] == smoke["duplicate_attempts"]
        assert summary["latency_sample_count"] == smoke["valid_messages"]
        assert summary["input_lag_final"] == 0 and summary["output_lag_final"] == 0
        assert summary["drain_duration"] <= instrumentation["drain_timeout_seconds"]
        assert summary["spark_progress_input_rows"] == smoke["valid_messages"] + smoke["invalid_messages"]
        assert summary["unexpected_outputs"] == 0
        assert (run_path / "spark_progress.jsonl").stat().st_size > 0
        assert (run_path / "stage_metrics.csv").stat().st_size > 0
        assert (run_path / "resource_metrics.csv").stat().st_size > 0
        progress_events = [json.loads(line) for line in
                           (run_path / "spark_progress.jsonl").read_text("utf-8").splitlines()]
        assert any(row["event"] == "query_exit_observed" and row["status"] == "completed"
                   for row in progress_events)
        with (run_path / "stage_metrics.csv").open(encoding="utf-8", newline="") as stream:
            assert "kafka_sink_write" in {row["stage"] for row in csv.DictReader(stream)}
        window_start = datetime.fromisoformat(producer_rows[0]["produced_at"]) + timedelta(
            seconds=instrumentation["warmup_seconds"])
        window_end = min(
            window_start + timedelta(seconds=instrumentation["measurement_seconds"]),
            datetime.fromisoformat(producer_rows[-1]["produced_at"]),
        )
        finish_run(run_path, "completed", {
            "producer_result": producer_result,
            "measurement_window": {"start": window_start.isoformat(),
                                   "end": window_end.isoformat()},
        })
        print(json.dumps({"run_id": run_id, "run_path": str(run_path),
                          "summary": summary}, ensure_ascii=False))
    except Exception as error:
        from experiments.common.run_manager import utc_now

        sample = {"run_id": run_id, "recorded_at": utc_now(),
                  "stage": "smoke_runner", "reason": str(error),
                  "error_type": type(error).__name__}
        append_csv(run_path / "errors.csv", sample, list(sample))
        finish_run(run_path, "failed")
        raise
    finally:
        if lag_monitor is not None and lag_monitor.poll() is None:
            lag_monitor.terminate()
            lag_monitor.wait(timeout=10)
        if monitor is not None and monitor.poll() is None:
            monitor.terminate()
            monitor.wait(timeout=10)
        config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    smoke_main()
