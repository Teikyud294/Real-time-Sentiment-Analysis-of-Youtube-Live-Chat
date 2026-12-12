"""Quản lý run_id và file metrics, không ghi đè run cũ."""

from __future__ import annotations

import csv
import json
import os
import hashlib
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any



def utc_now() -> str:
    """Trả timestamp UTC có timezone để nối dữ liệu giữa các process."""
    return datetime.now(timezone.utc).isoformat()


def create_run(root: Path, run_id: str, metadata: dict[str, Any]) -> Path:
    """Tạo thư mục riêng và metadata ban đầu; từ chối run_id đã tồn tại."""
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in run_id):
        raise ValueError("run_id must contain only letters, digits, _ or -")
    path = root / run_id
    path.mkdir(parents=True, exist_ok=False)
    metadata = {**metadata, "run_id": run_id, "start_time": utc_now(),
                "end_time": None, "status": "incomplete"}
    (path / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return path


def finish_run(path: Path, status: str, updates: dict[str, Any] | None = None) -> None:
    """Ghi trạng thái cuối mà không thay đổi raw metrics của run."""
    if status not in {"completed", "failed", "incomplete"}:
        raise ValueError("Invalid run status")
    file = path / "metadata.json"
    metadata = json.loads(file.read_text(encoding="utf-8"))
    metadata.update(updates or {})
    metadata.update({"end_time": utc_now(), "status": status})
    file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_csv(path: Path, row: dict[str, Any], fields: list[str]) -> None:
    """Append một hàng CSV trong process sở hữu file; ghi header một lần."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    """Append raw JSON theo từng dòng từ một process duy nhất."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


def record_worker_event(kind: str, **details: Any) -> None:
    """Ghi sự kiện cache hoặc task vào file riêng của PID khi có experiment run."""
    run_id = os.environ.get("EXPERIMENT_RUN_ID")
    if not run_id:
        return
    root = Path(os.environ.get("EXPERIMENT_METRICS_ROOT", "output/experiments"))
    pid = os.getpid()
    append_jsonl(root / run_id / "worker_events" / f"{pid}.jsonl", {
        "run_id": run_id, "recorded_at": utc_now(), "worker_pid": pid,
        "event": kind, **details,
    })


def update_run(path: Path, updates: dict[str, Any]) -> None:
    """Cập nhật metadata tại ranh giới phase mà không kết thúc run."""
    file = path / "metadata.json"
    metadata = json.loads(file.read_text(encoding="utf-8"))
    metadata.update(updates)
    file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def command(args: list[str], root: Path, timeout: int = 30) -> str:
    """Chạy Docker CLI bằng tham số tách rời và báo lỗi có ngữ cảnh."""
    result = subprocess.run(args, cwd=root, capture_output=True, text=True,
                            encoding="utf-8", timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args[:4])}: {result.stderr[-1500:]}")
    return result.stdout.strip()


def database_query(root: Path, sql: str, credentials: dict[str, str]) -> str:
    """Đọc schema riêng qua psql; credentials chỉ truyền cho process, không ghi log."""
    return command([
        "docker", "exec", "ytblc-postgres", "psql", "-U",
        credentials["POSTGRES_USER"], "-d", credentials["POSTGRES_DB"],
        "-tAc", sql,
    ], root)


def container_runtime(root: Path, name: str) -> dict[str, Any]:
    """Đọc image và CPU/RAM limit thực tế từ Docker inspect."""
    item = json.loads(command(["docker", "inspect", name], root))[0]
    host = item["HostConfig"]
    return {"image": item["Config"]["Image"], "image_id": item["Image"],
            "container_id": item["Id"],
            "nano_cpus": host.get("NanoCpus"), "memory_bytes": host.get("Memory")}


def worker_cache_summary(run_path: Path) -> dict[str, Any]:
    """Đếm cache miss và PID hoạt động qua nhiều Spark micro-batch."""
    events = []
    for path in (run_path / "worker_events").glob("*.jsonl"):
        events.extend(json.loads(line) for line in path.read_text("utf-8").splitlines())
    model_loads = [event for event in events if event["event"] == "model_load"]
    preprocessing_loads = [event for event in events if event["event"] == "preprocessing_load"]
    metadata = json.loads((run_path / "metadata.json").read_text("utf-8"))
    measurement_start = metadata.get("measurement_window", {}).get("start")
    batches: dict[int, set[int]] = {}
    for event in events:
        if event["event"] == "partition":
            batches.setdefault(event["worker_pid"], set()).add(event["batch_id"])
    return {
        "model_load_count": len(model_loads) if events else None,
        "preprocessing_load_count": len(preprocessing_loads) if events else None,
        "worker_pid_count": len(batches) if events else None,
        "reused_worker_count": sum(len(ids) > 1 for ids in batches.values()) if events else None,
        "model_reload_within_worker": any(
            sum(event["worker_pid"] == pid for event in model_loads) > 1 for pid in batches
        ) if events else None,
        "model_loads_after_warmup": sum(event["recorded_at"] >= measurement_start
                                        for event in model_loads)
        if events and measurement_start else None,
        "preprocessing_loads_after_warmup": sum(event["recorded_at"] >= measurement_start
                                                for event in preprocessing_loads)
        if events and measurement_start else None,
    }


def validate_profile(root: Path, profile: dict[str, Any]) -> None:
    """Đối chiếu profile với Spark, DB và Compose thực tế trước khi chạy."""
    import yaml

    streaming = yaml.safe_load((root / "configs/streaming.yaml").read_text("utf-8"))
    database = yaml.safe_load((root / "configs/database.yaml").read_text("utf-8"))
    compose = yaml.safe_load((root / "docker-compose.yml").read_text("utf-8"))
    checks = (
        (streaming["inference"]["model_name"], profile["model_name"]),
        (streaming["inference"]["device"], profile["device"]),
        (streaming["inference"]["batch_size"], profile["inference_batch_size"]),
        (streaming["spark"]["master"], profile["spark_master"]),
        (streaming["spark"]["driver_memory"], profile["spark_driver_memory"]),
        (streaming["spark"]["trigger_interval"], profile["trigger_interval"]),
        (database["kafka"]["batch_size"], profile["database_batch_size"]),
        (compose["services"]["spark-sentiment"]["cpus"], profile["spark_cpus"]),
        (compose["services"]["spark-sentiment"]["mem_limit"], profile["spark_memory"]),
    )
    if any(actual != expected for actual, expected in checks):
        raise ValueError(f"Profile differs from current runtime configuration: {checks}")


def run_repetition(root: Path, profile: dict[str, Any], repetition: int,
                   credentials: dict[str, str], *, workload_path: Path | None = None,
                   run_kind: str = "sv", model_name: str | None = None,
                   block: int | None = None) -> dict[str, Any]:
    """Giữ Spark/DB hoạt động từ readiness qua warm-up, measurement và drain."""
    import yaml

    from experiments.common.metrics_collector import (
        kafka_committed, kafka_latest, progress_offsets, read_csv, sample_lag,
        summarize,
    )

    suffix = uuid.uuid4().hex[:12]
    model_name = model_name or profile["model_name"]
    run_id = f"{run_kind}-{suffix}"
    input_topic, output_topic = f"{run_kind}-input-{suffix}", f"{run_kind}-output-{suffix}"
    schema, group = f"{run_kind.replace('-', '_')}_{suffix}", f"{run_kind}-db-{suffix}"
    warmup_count = int(profile["warmup_seconds"] * profile["target_rate_messages_per_second"])
    measurement_count = int(profile["measurement_seconds"] * profile["target_rate_messages_per_second"])
    input_partitions = int(profile["kafka_partitions"])
    output_partitions = int(profile.get("kafka_output_partitions", input_partitions))
    replication_factor = int(profile.get("replication_factor", 1))
    total = warmup_count + measurement_count
    selected = json.loads((root / "models/deployment/manifest.json").read_text("utf-8"))[
        "models"][model_name]
    artifact_dir = root / "models/deployment" / selected["path"]
    artifact_metadata = json.loads((artifact_dir / "metadata.json").read_text("utf-8"))
    artifacts = [path for path in artifact_dir.iterdir() if path.is_file() and path.name != "metadata.json"]
    metadata = {
        "experiment_name": profile["experiment_name"], "repetition": repetition,
        "block": block, "model_name": model_name, "model_version": selected["run_id"],
        "artifact_identifier": str(artifact_dir.relative_to(root)).replace("\\", "/"),
        "artifact_sha256": artifact_metadata.get("artifact_sha256"),
        "artifact_size_bytes": sum(path.stat().st_size for path in artifacts),
        "dataset_identifier": "fixed_raw_three_domain_workload",
        "workload_seed": profile["workload_seed"], "domains": ["esports", "football", "music"],
        "workload_path": (str(workload_path.relative_to(root)).replace("\\", "/")
                          if workload_path else None),
        "workload_sha256": (hashlib.sha256(workload_path.read_bytes()).hexdigest()
                            if workload_path else None),
        "target_rate_messages_per_second": profile["target_rate_messages_per_second"],
        "total_valid_messages": total, "warmup_messages": warmup_count,
        "measurement_messages": measurement_count,
        "kafka_partitions": profile["kafka_partitions"],
        "kafka_output_partitions": output_partitions,
        "replication_factor": replication_factor,
        "partition_key_strategy": "workload_index_v1" if workload_path else "message_id_v1",
        "input_topic": input_topic, "output_topic": output_topic,
        "database_schema": schema, "database_group": group,
        "spark_master": profile["spark_master"],
        "spark_trigger_interval": profile["trigger_interval"],
        "inference_batch_size": profile["inference_batch_size"],
        "database_consumer_batch_size": profile["database_batch_size"],
        "warmup_seconds": profile["warmup_seconds"],
        "measurement_seconds": profile["measurement_seconds"],
        "drain_timeout_seconds": profile["drain_timeout_seconds"],
        "sample_interval_seconds": profile["sampling_interval_seconds"],
        "lag_sampling_method": "kafka_client",
        "dependency_versions": [line.strip() for line in
                                (root / "requirements.txt").read_text("utf-8").splitlines()
                                if line.startswith(("pyspark==", "kafka-python==", "psycopg"))],
        "instrumentation_mode": profile["instrumentation_mode"],
        "git_commit": command(["git", "rev-parse", "HEAD"], root),
    }
    run_path = create_run(root / "output/experiments", run_id, metadata)
    (run_path / "errors.csv").write_text("run_id,recorded_at,stage,reason,error_type\n", "utf-8")
    (run_path / "stage_metrics.csv").write_text(
        "run_id,batch_id,partition_id,task_attempt_id,worker_pid,model_name,message_count,status,stage,duration_ms\n",
        "utf-8",
    )
    config_path = root / "configs" / f"database-{run_id}.yaml"
    streaming_path = root / "configs" / f"streaming-{run_id}.yaml"
    processes: dict[str, subprocess.Popen] = {}
    logs = []
    containers = {"spark": f"metrics-spark-{suffix}",
                  "database": f"metrics-db-{suffix}",
                  "producer": f"metrics-producer-{suffix}",
                  "lag": f"metrics-lag-{suffix}"}
    status = "failed"
    try:
        for topic, partitions in ((input_topic, input_partitions),
                                  (output_topic, output_partitions)):
            command(["docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-topics.sh",
                     "--bootstrap-server", "localhost:9092", "--create", "--topic", topic,
                     "--partitions", str(partitions),
                     "--replication-factor", str(replication_factor)], root)
            command(["docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-topics.sh",
                     "--bootstrap-server", "localhost:9092", "--describe", "--topic", topic], root)
        database = yaml.safe_load((root / "configs/database.yaml").read_text("utf-8"))
        database["kafka"].update({"topic": output_topic, "group_id": group})
        database["database"]["schema"] = schema
        database["kafka"]["batch_size"] = profile["database_batch_size"]
        config_path.write_text(yaml.safe_dump(database), encoding="utf-8")

        streaming = yaml.safe_load((root / "configs/streaming.yaml").read_text("utf-8"))
        streaming["kafka"].update({"input_topic": input_topic, "output_topic": output_topic})
        streaming["spark"].update({"master": profile["spark_master"],
                                   "driver_memory": profile["spark_driver_memory"],
                                   "trigger_interval": profile["trigger_interval"],
                                   "checkpoint_location": f"checkpoints/spark_streaming/{run_id}"})
        streaming["inference"].update({"model_name": model_name, "device": profile["device"],
                                       "batch_size": profile["inference_batch_size"],
                                       "num_threads": profile.get("inference_threads", 1)})
        streaming_path.write_text(yaml.safe_dump(streaming), encoding="utf-8")

        def launch(label: str, args: list[str]) -> None:
            """Khởi động process nền và giữ log riêng cho từng component."""
            stream = (run_path / f"{label}.log").open("w", encoding="utf-8")
            logs.append(stream)
            processes[label] = subprocess.Popen(args, cwd=root, stdout=stream,
                                                  stderr=subprocess.STDOUT)

        runtime_image = profile.get("runtime_images", {}).get(
            model_name, os.environ.get("SPARK_IMAGE", "ytblc-spark-ml:3.5.6-v1"))
        spark_env = {**os.environ, "SPARK_IMAGE": runtime_image}
        spark_log = (run_path / "spark.log").open("w", encoding="utf-8")
        logs.append(spark_log)
        processes["spark"] = subprocess.Popen(
            ["docker", "compose", "--profile", "streaming", "run", "--rm",
                         "-T", "--no-deps", "--name", containers["spark"],
                         "spark-sentiment", "python", "-m", "src.streaming.spark_consumer",
                         "--config", f"/app/configs/{streaming_path.name}",
                         "--input-topic", input_topic, "--output-topic", output_topic,
                         "--checkpoint", f"checkpoints/spark_streaming/{run_id}",
                         "--run-id", run_id, "--metrics-mode", profile["instrumentation_mode"]],
            cwd=root, stdout=spark_log, stderr=subprocess.STDOUT, env=spark_env)
        launch("database", ["docker", "compose", "--profile", "database", "run", "--rm",
                            "-T", "--no-deps", "--name", containers["database"],
                            "postgres-consumer", "python", "-m", "src.database.consumer",
                            "--config", f"/app/configs/{config_path.name}", "--run-id", run_id])
        ready_deadline = time.monotonic() + profile["readiness_timeout_seconds"]
        while time.monotonic() < ready_deadline:
            if any(processes[name].poll() is not None for name in ("spark", "database")):
                raise RuntimeError("Streaming or database process exited during readiness")
            progress = run_path / "spark_progress.jsonl"
            spark_ready = progress.exists() and '"event": "started"' in progress.read_text("utf-8")
            db_ready = "consumer_ready" in (run_path / "database.log").read_text("utf-8")
            if spark_ready and db_ready:
                break
            time.sleep(1)
        else:
            raise TimeoutError("Spark query or DB consumer group did not become ready")
        update_run(run_path, {"readiness_completed_at": utc_now(),
                              "runtime_containers": {
                                  name: container_runtime(root, container)
                                  for name, container in {
                                      "kafka": "ytblc-kafka", "postgres": "ytblc-postgres",
                                      "spark": containers["spark"],
                                      "database": containers["database"],
                                  }.items()},
                              "pre_run_conditions": {"kafka_connectivity": "verified",
                                                     "database_connectivity": "verified"}})
        monitor_seconds = (profile["warmup_seconds"] + profile["measurement_seconds"] +
                           profile["drain_timeout_seconds"] +
                           profile["warmup_completion_timeout_seconds"] + 60)
        launch("resources", [sys.executable, "-m", "experiments.common.resource_monitor",
                             "--run-path", str(run_path), "--seconds", str(monitor_seconds),
                             "--interval", str(profile["sampling_interval_seconds"])])
        launch("lag", ["docker", "compose", "--profile", "database", "run", "--rm",
                       "-T", "--no-deps", "--name", containers["lag"],
                       "postgres-consumer", "python", "-m",
                       "experiments.common.metrics_collector", "--run-path",
                       f"/app/output/experiments/{run_id}", "--input-topic", input_topic,
                       "--output-topic", output_topic, "--group", group,
                       "--bootstrap", "kafka:29092", "--lag-seconds",
                       str(monitor_seconds), "--interval",
                       str(profile["sampling_interval_seconds"])])
        monitor_deadline = time.monotonic() + 30
        while time.monotonic() < monitor_deadline:
            if any(processes[label].poll() is not None for label in ("lag", "resources")):
                raise RuntimeError("Metrics collector exited before warm-up")
            if ((run_path / "lag_metrics.csv").exists() and
                    (run_path / "resource_metrics.csv").exists()):
                break
            time.sleep(.5)
        else:
            raise TimeoutError("Lag or resource monitor did not produce a readiness sample")
        launch("producer", ["docker", "compose", "--profile", "database", "run", "--rm",
                            "-T", "--no-deps", "--name", containers["producer"],
                            "postgres-consumer", "python", "-m",
                            "experiments.common.replay_producer", "--run-id", run_id,
                            "--topic", input_topic, "--rate",
                            str(profile["target_rate_messages_per_second"]),
                            "--warmup-count", str(warmup_count),
                            "--measurement-count", str(measurement_count),
                            "--seed", str(profile["workload_seed"]),
                            *( ["--workload-jsonl", f"/app/{workload_path.relative_to(root).as_posix()}"]
                               if workload_path else []),
                            "--phase-control-timeout",
                            str(profile["warmup_completion_timeout_seconds"] + 30)])
        producer_ready_deadline = time.monotonic() + 30
        while time.monotonic() < producer_ready_deadline:
            if (run_path / "producer_metrics.csv").exists():
                break
            if processes["producer"].poll() is not None:
                raise RuntimeError("Producer exited before warm-up")
            time.sleep(.5)
        else:
            raise TimeoutError("Producer did not start warm-up")
        current = json.loads((run_path / "metadata.json").read_text("utf-8"))
        current["runtime_containers"]["producer"] = container_runtime(root, containers["producer"])
        update_run(run_path, {"runtime_containers": current["runtime_containers"]})
        warmup_deadline = time.monotonic() + profile["warmup_seconds"] + profile[
            "warmup_completion_timeout_seconds"]
        while time.monotonic() < warmup_deadline:
            if any(processes[name].poll() is not None for name in
                   ("spark", "database", "producer", "lag", "resources")):
                raise RuntimeError("Component exited during warm-up")
            producer_rows = read_csv(run_path / "producer_metrics.csv")
            warmup_acks = sum(row.get("phase") == "warmup" and
                              row.get("status") == "acknowledged" for row in producer_rows)
            if warmup_acks == warmup_count:
                count = int(database_query(root,
                    f"SELECT count(*) FROM {schema}.sentiment_predictions WHERE run_id='{run_id}'",
                    credentials))
                first = datetime.fromisoformat(producer_rows[0]["produced_at"])
                cache_ready = worker_cache_summary(run_path)
                if (count == warmup_count and
                    (datetime.now(timezone.utc) - first).total_seconds() >= profile["warmup_seconds"] and
                    cache_ready["model_load_count"] and
                    cache_ready["preprocessing_load_count"]):
                    break
            time.sleep(2)
        else:
            raise TimeoutError("Warm-up messages did not complete through PostgreSQL")
        update_run(run_path, {"warmup_completed_at": utc_now(),
                              "warmup_acknowledged": warmup_acks})
        (run_path / "measurement.start").write_text(utc_now() + "\n", "utf-8")
        producer_deadline = time.monotonic() + profile["measurement_seconds"] + 40
        while processes["producer"].poll() is None and time.monotonic() < producer_deadline:
            if any(processes[name].poll() is not None for name in
                   ("spark", "database", "lag", "resources")):
                raise RuntimeError("Spark or DB exited during measurement")
            time.sleep(1)
        if processes["producer"].poll() is None or processes["producer"].returncode:
            raise RuntimeError("Producer did not complete measurement successfully")
        producer_rows = read_csv(run_path / "producer_metrics.csv")
        measured = [row for row in producer_rows if row.get("phase") == "measurement"]
        if len(measured) != measurement_count:
            raise RuntimeError(f"Expected {measurement_count} measurement attempts, got {len(measured)}")
        first_measured = datetime.fromisoformat(measured[0]["produced_at"])
        measurement_end = first_measured.timestamp() + profile["measurement_seconds"]
        window_end = datetime.fromtimestamp(measurement_end, timezone.utc)
        partitions = {str(index): sum(row["status"] == "acknowledged" and
                                       row["partition"] == str(index)
                                       for row in producer_rows)
                      for index in range(profile["kafka_partitions"])}
        update_run(run_path, {"measurement_window": {
            "start": first_measured.isoformat(), "end": window_end.isoformat(),
        }, "measurement_acknowledged": sum(row["status"] == "acknowledged" for row in measured),
            "input_partition_acknowledged_counts": partitions})
        elapsed_after_window = max(0, (datetime.now(timezone.utc) - window_end).total_seconds())
        drain_deadline = time.monotonic() + max(
            0, profile["drain_timeout_seconds"] - elapsed_after_window)
        drained = False
        while time.monotonic() < drain_deadline:
            if any(processes[name].poll() is not None for name in
                   ("spark", "database", "lag", "resources")):
                raise RuntimeError("Spark or DB exited during drain")
            count = int(database_query(root,
                f"SELECT count(*) FROM {schema}.sentiment_predictions WHERE run_id='{run_id}'",
                credentials))
            if count == total:
                input_latest = kafka_latest(input_topic)
                input_done = progress_offsets(run_path / "spark_progress.jsonl")
                output_latest = kafka_latest(output_topic)
                output_done = kafka_committed(output_topic, group)
                if (len(input_latest) == input_partitions and
                    len(output_latest) == output_partitions and
                    input_latest == input_done and output_latest == output_done):
                    drained = True
                    break
            time.sleep(2)
        drain_completed_at = datetime.now(timezone.utc)
        update_run(run_path, {"drain_completed_at": drain_completed_at.isoformat() if drained else None,
                              "drain_duration_seconds": max(
                                  0, (drain_completed_at - window_end).total_seconds()),
                              "drain_timed_out": not drained})
        command(["docker", "stop", "--time", "5", containers["lag"]], root, timeout=20)
        processes["lag"].wait(timeout=20)
        processes["resources"].terminate()
        processes["resources"].wait(timeout=10)
        sample_lag(run_path, input_topic, output_topic, group)
        lag_times = sorted({row["sampled_at"] for row in
                            read_csv(run_path / "lag_metrics.csv")})
        resource_times = sorted({row["sampled_at"] for row in
                                 read_csv(run_path / "resource_metrics.csv")
                                 if row["service_name"] == "kafka"})
        observed_intervals = {}
        for name, values in (("lag", lag_times), ("resource", resource_times)):
            intervals = [(datetime.fromisoformat(later) -
                          datetime.fromisoformat(earlier)).total_seconds()
                         for earlier, later in zip(values, values[1:])]
            observed_intervals[name] = statistics.median(intervals) if intervals else None
        update_run(run_path, {"observed_median_sample_interval_seconds": observed_intervals})
        persisted = set(json.loads(database_query(root,
            f"SELECT coalesce(json_agg(message_id),'[]'::json) FROM {schema}.sentiment_predictions WHERE run_id='{run_id}'",
            credentials)))
        from experiments.common.metrics_collector import kafka_latest
        output_count = sum(kafka_latest(output_topic).values())
        output_text = command([
            "docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-console-consumer.sh",
            "--bootstrap-server", "localhost:9092", "--topic", output_topic,
            "--from-beginning", "--max-messages", str(output_count),
            "--timeout-ms", "10000",
        ], root, timeout=60) if output_count else ""
        output_records = [json.loads(line) for line in output_text.splitlines() if line.strip()]
        if any(row.get("run_id") != run_id for row in output_records):
            raise RuntimeError("Output topic contains a different experiment run_id")
        output_ids = {row["message_id"] for row in output_records}
        acknowledged = {row["message_id"] for row in producer_rows if row["status"] == "acknowledged"}
        phases = {row["message_id"]: row["phase"] for row in producer_rows}
        for message_id in sorted(acknowledged | output_ids | persisted):
            sample = {"run_id": run_id, "message_id": message_id,
                      "phase": phases.get(message_id),
                      "acknowledged": int(message_id in acknowledged),
                      "output": int(message_id in output_ids),
                      "persisted": int(message_id in persisted)}
            append_csv(run_path / "reconciliation.csv", sample, list(sample))
        cache = worker_cache_summary(run_path)
        update_run(run_path, {"worker_cache": cache})
        summary = summarize(run_path, persisted)
        invalid_clock = any(row["measurement_status"].startswith("invalid") for row in
                            read_csv(run_path / "latency_metrics.csv"))
        status = "completed" if (drained and len(acknowledged) == total and
            len(persisted) == total and output_count == total and
            acknowledged == persisted == output_ids and
            summary["spark_failed_batches"] == 0 and
            summary["database_failed_poll_attempts"] == 0 and
            summary["producer_measurement_acknowledged_count"] == measurement_count and
            summary["measurement_latency_sample_count"] == measurement_count and
            not invalid_clock and cache["model_load_count"] is not None and
            cache["preprocessing_load_count"] is not None and
            cache["reused_worker_count"] > 0 and
            cache["model_loads_after_warmup"] == 0 and
            cache["preprocessing_loads_after_warmup"] == 0 and
            cache["model_reload_within_worker"] is False) else "incomplete"
        finish_run(run_path, status)
        return {"run_id": run_id, "status": status, "summary": summary,
                "worker_cache": cache, "run_path": str(run_path)}
    except Exception as error:
        sample = {"run_id": run_id, "recorded_at": utc_now(),
                  "stage": "system_validation", "reason": str(error),
                  "error_type": type(error).__name__}
        append_csv(run_path / "errors.csv", sample, list(sample))
        finish_run(run_path, "failed")
        return {"run_id": run_id, "status": "failed", "error": str(error),
                "run_path": str(run_path)}
    finally:
        lag_process = processes.get("lag")
        if lag_process is not None and lag_process.poll() is None:
            subprocess.run(["docker", "stop", "--time", "5", containers["lag"]],
                           cwd=root, capture_output=True, timeout=20)
            lag_process.wait(timeout=20)
        resource_process = processes.get("resources")
        if resource_process is not None and resource_process.poll() is None:
            resource_process.terminate()
            resource_process.wait(timeout=10)
        for label in ("producer", "spark", "database"):
            process = processes.get(label)
            if process is not None and process.poll() is None:
                subprocess.run(["docker", "stop", "--time", "30", containers[label]],
                               cwd=root, capture_output=True, timeout=45)
                process.wait(timeout=45)
        for stream in logs:
            stream.close()
        config_path.unlink(missing_ok=True)
        streaming_path.unlink(missing_ok=True)


def run_system_validation(root: Path) -> list[dict[str, Any]]:
    """Chạy ba repetition tuần tự và tổng hợp các run-level metrics."""
    import yaml
    from dotenv import dotenv_values

    from experiments.common.metrics_collector import read_csv

    profile = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))[
        "system_validation"]
    validate_profile(root, profile)
    command(["docker", "compose", "up", "-d", "kafka", "postgres"], root, timeout=120)
    command(["docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-topics.sh",
             "--bootstrap-server", "localhost:9092", "--list"], root)
    credentials = dotenv_values(root / ".env")
    if database_query(root, "SELECT 1", credentials) != "1":
        raise RuntimeError("PostgreSQL connectivity check failed")
    output = root / "output/experiments/system_validation"
    output.mkdir(parents=True, exist_ok=True)
    comparison = output / "comparison.csv"
    previous = read_csv(comparison) if comparison.exists() else []
    completed = {int(row["repetition"]): row for row in previous
                 if row["status"] == "completed" and row.get("input_lag_peak")
                 and row.get("output_lag_peak") and row.get("lag_sampling_method") == "kafka_client"}
    if comparison.exists():
        archive = uuid.uuid4().hex[:8]
        comparison.rename(output / f"comparison_previous_{archive}.csv")
        prior_summary = output / "summary.json"
        if prior_summary.exists():
            prior_summary.rename(output / f"summary_previous_{archive}.json")
    runs = []
    for repetition in range(1, profile["repetitions"] + 1):
        if repetition in completed:
            row = completed[repetition]
            append_csv(comparison, row, list(row))
            runs.append({"run_id": row["run_id"], "status": "completed"})
            continue
        result = run_repetition(root, profile, repetition, credentials)
        runs.append(result)
        summary = result.get("summary", {})
        cache = result.get("worker_cache", {})
        row = {"repetition": repetition, "run_id": result["run_id"],
               "lag_sampling_method": "kafka_client",
               "status": result["status"], "acknowledged": summary.get("producer_acknowledged"),
               "measurement_acknowledged": summary.get("producer_measurement_acknowledged_count"),
               "persisted": summary.get("persisted_unique"), "missing": summary.get("missing_valid"),
               "unexpected": summary.get("unexpected_outputs"),
               "duplicates": summary.get("database_duplicates"),
               "offered_rate": summary.get("producer_measurement_offered_rate"),
               "producer_rate": summary.get("producer_measurement_acknowledged_rate"),
               "spark_rate": summary.get("spark_measurement_processing_rate"),
               "database_rate": summary.get("database_measurement_completion_rate"),
               "latency_mean_ms": summary.get("measurement_latency_mean"),
               "latency_p50_ms": summary.get("measurement_latency_p50"),
               "latency_p95_ms": summary.get("measurement_latency_p95"),
               "latency_p99_ms": summary.get("measurement_latency_p99"),
               "input_lag_peak": summary.get("input_lag_measurement_peak"),
               "output_lag_peak": summary.get("output_lag_measurement_peak"),
               "input_lag_final": summary.get("input_lag_final"),
               "output_lag_final": summary.get("output_lag_final"),
               "drain_seconds": summary.get("drain_duration"),
               "spark_cpu_mean": summary.get("spark-sentiment_cpu_measurement_mean"),
               "spark_cpu_peak": summary.get("spark-sentiment_cpu_measurement_max"),
               "spark_memory_mean_mib": summary.get("spark-sentiment_memory_measurement_mean"),
               "spark_memory_peak_mib": summary.get("spark-sentiment_memory_measurement_max"),
               "model_load_count": cache.get("model_load_count")}
        for service in ("producer", "kafka", "postgres-consumer", "postgres"):
            for metric in ("cpu", "memory"):
                for statistic in ("mean", "max"):
                    row[f"{service}_{metric}_{statistic}"] = summary.get(
                        f"{service}_{metric}_measurement_{statistic}")
        append_csv(comparison, row, list(row))
        print(json.dumps({"repetition": repetition, "run_id": result["run_id"],
                          "status": result["status"], "error": result.get("error")},
                         ensure_ascii=False), flush=True)
    comparison_rows = read_csv(comparison)
    numeric = {}
    for name in comparison_rows[0]:
        values = [float(row[name]) for row in comparison_rows if row[name] and
                  name not in {"repetition", "run_id", "status", "lag_sampling_method"}]
        if values:
            numeric[name] = {"mean": statistics.mean(values),
                             "stddev": statistics.pstdev(values), "sample_count": len(values)}
    (output / "summary.json").write_text(json.dumps({
        "status": "PASS" if all(run["status"] == "completed" for run in runs) else "FAIL",
        "run_ids": [run["run_id"] for run in runs], "run_level_metrics": numeric,
        "aggregation": "mean and population standard deviation across repetitions",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return runs
