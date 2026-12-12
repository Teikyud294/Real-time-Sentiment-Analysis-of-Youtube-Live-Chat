"""EXP06: đo ảnh hưởng Kafka input partitions trên baseline streaming cố định."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from pathlib import Path

import pandas as pd
import yaml
from dotenv import dotenv_values

from experiments.common.metrics_collector import read_csv
from experiments.common.run_manager import command, run_repetition
from experiments.model_streaming_benchmark import prepare_workload

ROOT = Path(__file__).resolve().parents[1]


def profile_for(root: Path, rate: int, partitions: int, *, pilot: bool) -> dict:
    """Tạo profile cho runner chung mà không sửa cấu hình EXP03."""
    config = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))[
        "partition_scalability"]
    if partitions not in config["partition_counts"] or rate <= 0:
        raise ValueError("Invalid partition count or offered rate")
    if config["spark_master"] != "local[4]" or config["kafka_output_partitions"] != 4:
        raise ValueError("EXP06 fixed Spark/output partition protocol changed")
    return {**config, "kafka_partitions": partitions,
            "target_rate_messages_per_second": rate,
            "measurement_seconds": (config["pilot_measurement_seconds"] if pilot else
                                    config["measurement_seconds"]),
            "workload_seed": config["seed"],
            "experiment_name": "partition_scalability_pilot" if pilot else
                               "partition_scalability_official",
            "runtime_images": {config["model_name"]: "ytblc-spark-ml:3.5.6-v1"}}


def baseline(root: Path) -> dict:
    """Xác minh model đề xuất và trả trạng thái xác nhận hiện tại."""
    selected = json.loads((root / "output/experiments/model_selection/selected_model.json").read_text("utf-8"))
    manifest = json.loads((root / "models/deployment/manifest.json").read_text("utf-8"))
    model = selected["recommended_model"]
    if model != "lr" or manifest["models"][model]["run_id"] != "ml09_final_lr_candidate":
        raise ValueError("Provisional LR baseline differs from the deployment inventory")
    metadata = json.loads((root / "models/deployment/lr/metadata.json").read_text("utf-8"))
    artifact = root / "models/deployment/lr/model.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Deployment artifact checksum mismatch")
    return {"model": model, "run_id": metadata["model_version"],
            "artifact_sha256": metadata["artifact_sha256"],
            "confirmation_status": selected["confirmation_status"],
            "confirmed_model": selected.get("confirmed_model")}


def campaign_dir(root: Path, campaign: str) -> Path:
    """Giới hạn tên campaign để topic, schema và run ID an toàn."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,15}", campaign):
        raise ValueError("Campaign must use 1-16 lowercase letters, digits or underscores")
    return root / "output/experiments/partition_scalability" / campaign


def append_table(path: Path, row: dict) -> None:
    """Ghi thêm một run, giữ cả failed/incomplete cho audit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        fields = next(csv.reader(path.open(encoding="utf-8", newline="")))
        if set(row) != set(fields):
            raise ValueError(f"CSV schema differs: {path}")
    else:
        fields = list(row)
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def run_row(root: Path, outcome: dict, profile: dict, kind: str, campaign: str,
            repetition: int) -> dict:
    """Tóm tắt raw run theo metric definitions của collector."""
    summary = outcome.get("summary", {})
    run_id = outcome["run_id"]
    rows = read_csv(root / "output/experiments" / run_id / "producer_metrics.csv")
    batches = read_csv(root / "output/experiments" / run_id / "batch_metrics.csv")
    counts = [sum(row["status"] == "acknowledged" and row["partition"] == str(index)
                  for row in rows) for index in range(profile["kafka_partitions"])]
    mean_count = statistics.mean(counts) if counts else None
    return {"campaign": campaign, "kind": kind, "rate": profile["target_rate_messages_per_second"],
            "partitions": profile["kafka_partitions"], "repetition": repetition,
            "run_id": run_id, "status": outcome["status"], "error": outcome.get("error"),
            "attempted": summary.get("producer_attempted"),
            "acknowledged": summary.get("producer_acknowledged"),
            "persisted": summary.get("persisted_unique"),
            "missing": summary.get("missing_valid"),
            "duplicates": summary.get("database_duplicates"),
            "processing_failures": summary.get("spark_failed_batches"),
            "unexpected": summary.get("unexpected_outputs"),
            "measurement_samples": summary.get("measurement_latency_sample_count"),
            "measurement_expected": profile["target_rate_messages_per_second"] *
                                    profile["measurement_seconds"],
            "producer_failure_rate": (summary["producer_failed"] / summary["producer_attempted"]
                                      if summary.get("producer_attempted") else None),
            "spark_batch_failure_rate": (summary["spark_failed_batches"] / len(batches)
                                         if batches and summary.get("spark_failed_batches") is not None
                                         else None),
            "database_failure_rate": (summary["database_failed"] / summary["database_received"]
                                      if summary.get("database_received") else None),
            "completeness": (summary["persisted_unique"] / summary["producer_acknowledged"]
                             if summary.get("producer_acknowledged") and
                             summary.get("persisted_unique") is not None else None),
            "producer_msg_s": summary.get("producer_measurement_acknowledged_rate"),
            "spark_msg_s": summary.get("spark_measurement_processing_rate"),
            "database_msg_s": summary.get("database_measurement_completion_rate"),
            "spark_batch_count": summary.get("spark_trigger_execution_batch_count"),
            "mean_batch_size": summary.get("spark_batch_size_mean"),
            "spark_batch_mean_ms": summary.get("spark_trigger_execution_mean"),
            "spark_batch_sd_ms": summary.get("spark_trigger_execution_stddev"),
            "spark_batch_p50_ms": summary.get("spark_trigger_execution_p50"),
            "spark_batch_p95_ms": summary.get("spark_trigger_execution_p95"),
            "spark_batch_p99_ms": summary.get("spark_trigger_execution_p99"),
            "spark_batch_max_ms": summary.get("spark_trigger_execution_max"),
            "spark_boundary_batches": summary.get("spark_trigger_execution_boundary_batch_count"),
            "application_batch_mean_ms": summary.get("application_batch_duration_mean"),
            "e2e_mean_ms": summary.get("measurement_latency_mean"),
            "e2e_p50_ms": summary.get("measurement_latency_p50"),
            "e2e_p95_ms": summary.get("measurement_latency_p95"),
            "e2e_p99_ms": summary.get("measurement_latency_p99"),
            "e2e_max_ms": summary.get("measurement_latency_max"),
            "input_lag_peak": summary.get("input_lag_measurement_peak"),
            "output_lag_peak": summary.get("output_lag_measurement_peak"),
            "input_lag_final": summary.get("input_lag_final"),
            "output_lag_final": summary.get("output_lag_final"),
            "spark_cpu_mean": summary.get("spark-sentiment_cpu_measurement_mean"),
            "spark_cpu_peak": summary.get("spark-sentiment_cpu_measurement_max"),
            "spark_ram_mean_mib": summary.get("spark-sentiment_memory_measurement_mean"),
            "spark_ram_peak_mib": summary.get("spark-sentiment_memory_measurement_max"),
            "drain_seconds": summary.get("drain_duration"),
            "worker_pids": outcome.get("worker_cache", {}).get("worker_pid_count"),
            "model_loads_after_warmup": outcome.get("worker_cache", {}).get("model_loads_after_warmup"),
            "partition_min": min(counts) if counts else None,
            "partition_max": max(counts) if counts else None,
            "partition_mean": mean_count,
            "partition_sd": statistics.stdev(counts) if len(counts) > 1 else None,
            "partition_cv": (statistics.stdev(counts) / mean_count
                             if len(counts) > 1 and mean_count else None),
            "partition_counts_json": json.dumps(counts)}


def analyze(root: Path, output: Path) -> None:
    """Tổng hợp theo repetition rồi partition; không bỏ qua run lỗi."""
    path = output / "comparison.csv"
    if not path.exists():
        print(json.dumps({"status": "incomplete", "reason": "no_official_runs"}))
        return
    rows = pd.read_csv(path)
    expected = {(p, block) for p in (1, 2, 4, 8) for block in (1, 2, 3)}
    observed = set(zip(rows.partitions, rows.repetition))
    completed_slots = set(zip(rows.loc[rows.status.eq("completed"), "partitions"],
                              rows.loc[rows.status.eq("completed"), "repetition"]))
    complete = completed_slots == expected
    metrics = ["producer_msg_s", "spark_msg_s", "database_msg_s", "spark_batch_mean_ms",
               "spark_batch_p95_ms", "spark_batch_p99_ms", "mean_batch_size",
               "application_batch_mean_ms", "e2e_mean_ms", "e2e_p50_ms",
               "e2e_p95_ms", "e2e_p99_ms", "e2e_max_ms", "input_lag_peak",
               "output_lag_peak", "input_lag_final", "output_lag_final",
               "spark_cpu_mean", "spark_cpu_peak", "spark_ram_mean_mib",
               "spark_ram_peak_mib", "drain_seconds", "completeness", "partition_cv",
               "attempted", "acknowledged", "persisted", "missing", "duplicates",
               "processing_failures", "unexpected", "measurement_samples",
               "producer_failure_rate", "spark_batch_failure_rate", "database_failure_rate",
               "worker_pids", "model_loads_after_warmup"]
    completed = rows[rows.status.eq("completed")].copy()
    if completed.duplicated(["partitions", "repetition"]).any():
        raise ValueError("Multiple completed attempts in one partition/repetition slot")
    if len(completed):
        for metric in metrics:
            completed.loc[:, metric] = pd.to_numeric(
                completed[metric], errors="coerce") if metric in completed else float("nan")
        table = completed.groupby("partitions")[metrics].agg(["mean", "std", "min", "max"])
        table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
        table = table.reset_index()
        table["successful_repetitions"] = completed.groupby("partitions").size().values
        p1 = table.loc[table.partitions.eq(1)]
        if len(p1) and pd.notna(p1.iloc[0].spark_msg_s_mean) and p1.iloc[0].spark_msg_s_mean:
            table["throughput_speedup"] = table.spark_msg_s_mean / p1.iloc[0].spark_msg_s_mean
            table["partition_normalized_speedup"] = table.throughput_speedup / table.partitions
            table["e2e_p95_reduction_pct"] = (
                (p1.iloc[0].e2e_p95_ms_mean - table.e2e_p95_ms_mean) /
                p1.iloc[0].e2e_p95_ms_mean * 100)
        table.to_csv(output / "partition_summary.csv", index=False, encoding="utf-8")
    meta_path = output / "benchmark_metadata.json"
    metadata = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    metadata.update({"status": "completed" if complete else "incomplete",
                     "official_runs": len(rows), "successful_runs": int(rows.status.eq("completed").sum()),
                     "failed_attempts": int(rows.status.eq("failed").sum()),
                     "incomplete_attempts": int(rows.status.eq("incomplete").sum()),
                     "missing_slots": sorted([{"partitions": p, "repetition": r}
                                              for p, r in expected - completed_slots],
                                             key=lambda x: (x["repetition"], x["partitions"])),
                     "run_ids": rows.run_id.tolist()})
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps({"status": metadata["status"], "official_runs": len(rows),
                      "successful_runs": metadata["successful_runs"]}))


def execute(root: Path, args: argparse.Namespace) -> None:
    """Điều phối check, pilot và official với campaign tách biệt."""
    status = baseline(root)
    output = campaign_dir(root, args.campaign)
    if args.phase == "check":
        profile = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))[
            "partition_scalability"]
        print(json.dumps({"baseline": status, "profile": profile,
                          "campaign_path": str(output)}, ensure_ascii=False, indent=2))
        return
    if args.phase == "analyze":
        analyze(root, output)
        return
    if args.phase == "freeze":
        if status["confirmed_model"] != "lr" or status["confirmation_status"] != "confirmed":
            raise RuntimeError("Model confirmation is required before EXP06 freeze")
        pilot_rows = read_csv(output / "pilot.csv")
        if not any(row["status"] == "completed" and int(row["rate"]) == args.rate and
                   int(row["partitions"]) == 4 for row in pilot_rows):
            raise RuntimeError("A completed reference pilot at the selected rate is required")
        reference = next(row for row in pilot_rows if row["status"] == "completed" and
                         int(row["rate"]) == args.rate and int(row["partitions"]) == 4)
        reference_meta = json.loads((root / "output/experiments" / reference["run_id"] /
                                     "metadata.json").read_text("utf-8"))
        if reference_meta.get("partition_key_strategy") != "workload_index_v1":
            raise RuntimeError("Reference pilot must use stable workload_index partition keys")
        profile = profile_for(root, args.rate, 4, pilot=False)
        workload, workload_meta = prepare_workload(
            root, args.rate * (profile["warmup_seconds"] + profile["measurement_seconds"]),
            profile["seed"], output / "official_workload", allow_replay=True)
        rng = random.Random(profile["seed"])
        schedule = []
        for repetition in range(1, profile["repetitions"] + 1):
            order = list(profile["partition_counts"])
            rng.shuffle(order)
            schedule.extend({"partitions": partitions, "repetition": repetition}
                            for partitions in order)
        frozen = {"campaign": args.campaign, "profile": profile, "baseline": status,
                  "workload_path": str(workload.relative_to(root)).replace("\\", "/"),
                  "workload": workload_meta, "run_schedule": schedule,
                  "partition_key_strategy": "workload_index_v1"}
        output.mkdir(parents=True, exist_ok=True)
        frozen_path = output / "frozen_configuration.json"
        if frozen_path.exists():
            existing_frozen = json.loads(frozen_path.read_text("utf-8"))
            for key in ("campaign", "profile", "baseline", "workload_path", "workload"):
                if existing_frozen[key] != frozen[key]:
                    raise RuntimeError("Existing frozen configuration differs from requested freeze")
        frozen_path.write_text(
            json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", "utf-8")
        metadata_path = output / "benchmark_metadata.json"
        metadata = json.loads(metadata_path.read_text("utf-8")) if metadata_path.exists() else {}
        metadata.update({"baseline": status, "configuration": profile,
                         "configuration_scope": "frozen official protocol",
                         "official_model_confirmed": True,
                         "official_workload": workload_meta,
                         "official_workload_path": frozen["workload_path"],
                         "official_run_order": schedule, "status": "ready_for_official",
                         "frozen_configuration_path": "frozen_configuration.json"})
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(json.dumps({"status": "frozen", "campaign": args.campaign,
                          "rate": args.rate, "workload_sha256": workload_meta["sha256"]}))
        return
    if args.phase == "pilot":
        if (output / "frozen_configuration.json").exists():
            raise RuntimeError("Campaign is frozen; use a new campaign for additional pilots")
        rates = [args.rate] if args.rate else [30, 50, 100, 200]
        partitions = args.partitions or 4
    else:
        if status["confirmed_model"] != "lr" or status["confirmation_status"] != "confirmed":
            raise RuntimeError("Official EXP06 requires confirmed LR deployment baseline")
        frozen_path = output / "frozen_configuration.json"
        if not frozen_path.exists():
            raise RuntimeError("Freeze EXP06 configuration before official runs")
        frozen = json.loads(frozen_path.read_text("utf-8"))
        rate = frozen["profile"]["target_rate_messages_per_second"]
        if frozen["baseline"] != status or frozen["profile"] != profile_for(root, rate, 4, pilot=False):
            raise RuntimeError("Frozen model or experiment configuration changed")
        workload = root / frozen["workload_path"]
        if hashlib.sha256(workload.read_bytes()).hexdigest() != frozen["workload"]["sha256"]:
            raise RuntimeError("Frozen workload checksum changed")
        if args.phase == "run":
            schedule = [(args.partitions, args.repetition)]
        else:
            schedule = [(item["partitions"], item["repetition"])
                        for item in frozen["run_schedule"]]
        rates = []
    command(["docker", "compose", "up", "-d", "kafka", "postgres"], root, timeout=120)
    credentials = dotenv_values(root / ".env")
    for rate_value, partitions_value, repetition in (
        [(rate, partitions, 1) for rate in rates] if args.phase == "pilot" else
        [(rate, partitions, repetition) for partitions, repetition in schedule]):
        profile = profile_for(root, rate_value, partitions_value, pilot=args.phase == "pilot")
        if args.phase == "pilot":
            if any(row["status"] == "completed" and int(row["rate"]) == rate_value and
                   int(row["partitions"]) == partitions_value
                   for row in read_csv(output / "pilot.csv")):
                raise RuntimeError(f"Pilot P{partitions_value} at {rate_value} msg/s already completed")
            workload, workload_meta = prepare_workload(
                root, rate_value * (profile["warmup_seconds"] + profile["measurement_seconds"]),
                profile["seed"], output / "pilot_workloads" / f"p{partitions_value}_r{rate_value}",
                allow_replay=True)
        else:
            if any(row["status"] == "completed" and int(row["partitions"]) == partitions_value
                   and int(row["repetition"]) == repetition
                   for row in read_csv(output / "comparison.csv")):
                if args.phase == "official":
                    continue
                raise RuntimeError(f"P{partitions_value} repetition {repetition} already completed")
            workload_meta = frozen["workload"]
        kind = (f"exp06-{args.campaign}-pilot-p{partitions_value}-r{rate_value}"
                if args.phase == "pilot" else
                f"exp06-{args.campaign}-p{partitions_value}-b{repetition}")
        result = run_repetition(root, profile, repetition, credentials,
                                workload_path=workload, run_kind=kind,
                                model_name="lr", block=repetition)
        row = run_row(root, result, profile, args.phase, args.campaign, repetition)
        append_table(output / ("pilot.csv" if args.phase == "pilot" else "comparison.csv"), row)
        metadata = {"campaign": args.campaign, "baseline": status,
                    "configuration": profile, "workload": workload_meta,
                    "partition_key_strategy": "workload_index_v1",
                    "pilot_provisional": status["confirmation_status"] != "confirmed",
                    "raw_run_root": "output/experiments/<run_id>",
                    "spark_task_peak_concurrency": "unavailable",
                    "spark_slots_configured": 4}
        if args.phase == "pilot":
            pilot_rows = read_csv(output / "pilot.csv")
            metadata["configuration_scope"] = "last_pilot; all rates are listed in pilot.csv"
            metadata["pilot_run_ids"] = [item["run_id"] for item in pilot_rows]
            metadata["pilot_workload_paths"] = {
                f"p{item['partitions']}_r{item['rate']}":
                f"pilot_workloads/p{item['partitions']}_r{item['rate']}/workload_metadata.json"
                for item in pilot_rows}
        existing_meta_path = output / "benchmark_metadata.json"
        if existing_meta_path.exists():
            existing_meta = json.loads(existing_meta_path.read_text("utf-8"))
            metadata = {**existing_meta, **metadata}
        if args.phase != "pilot":
            metadata["configuration"] = frozen["profile"]
            metadata["configuration_scope"] = "frozen official protocol"
            metadata["official_workload"] = frozen["workload"]
            metadata["official_workload_path"] = frozen["workload_path"]
            metadata["official_run_order"] = frozen["run_schedule"]
        (output / "benchmark_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(json.dumps({"run_id": result["run_id"], "status": result["status"],
                          "rate": rate_value, "partitions": partitions_value,
                          "spark_msg_s": row["spark_msg_s"], "e2e_p95_ms": row["e2e_p95_ms"],
                          "input_lag_peak": row["input_lag_peak"]}), flush=True)
        if result["status"] != "completed":
            break
    if args.phase != "pilot":
        analyze(root, output)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Kiểm tra tham số CLI trước khi truy cập Docker hoặc dữ liệu campaign."""
    parser = argparse.ArgumentParser(description="EXP06 Kafka partition scalability benchmark")
    parser.add_argument("phase", choices=("check", "pilot", "freeze", "run", "official", "analyze"))
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--rate", type=int)
    parser.add_argument("--partitions", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    if args.phase == "freeze" and args.rate is None:
        parser.error("freeze requires --rate")
    if args.phase == "run" and (args.partitions is None or args.repetition is None):
        parser.error("run requires --partitions and --repetition")
    if args.phase not in {"pilot", "freeze"} and args.rate is not None:
        parser.error("--rate applies only to pilot or freeze")
    if args.phase not in {"pilot", "run"} and args.partitions is not None:
        parser.error("--partitions applies only to pilot or run")
    if args.phase != "run" and args.repetition is not None:
        parser.error("--repetition applies only to run")
    if args.rate is not None and args.rate <= 0:
        parser.error("--rate must be positive")
    return args


if __name__ == "__main__":
    execute(ROOT, parse_arguments())
