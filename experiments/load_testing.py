"""EXP02-A: benchmark tải và capacity cho pipeline streaming cố định."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import yaml
from dotenv import dotenv_values

from experiments.common.metrics_collector import read_csv
from experiments.common.run_manager import command, run_repetition
from experiments.model_streaming_benchmark import prepare_workload
from experiments.partition_scalability import append_table, baseline

ROOT = Path(__file__).resolve().parents[1]


def campaign_dir(root: Path, campaign: str) -> Path:
    """Trả thư mục campaign riêng và kiểm tra tên an toàn."""
    import re
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,15}", campaign):
        raise ValueError("Campaign must use 1-16 lowercase letters, digits or underscores")
    return root / "output/experiments/load_testing" / campaign


def profile_for(root: Path, rate: int, *, pilot: bool) -> dict:
    """Tạo profile EXP02-A giữ nguyên cấu hình P1 đã freeze."""
    config = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))["load_testing"]
    if rate <= 0 or config["kafka_input_partitions"] != 1:
        raise ValueError("Invalid rate or EXP02-A P1 baseline changed")
    return {**config, "kafka_partitions": 1,
            "target_rate_messages_per_second": rate,
            "measurement_seconds": config["pilot_measurement_seconds"] if pilot else config["measurement_seconds"],
            "workload_seed": config["seed"],
            "experiment_name": "load_testing_pilot" if pilot else "load_testing_official",
            "runtime_images": {"lr": "ytblc-spark-ml:3.5.6-v1"}}


def build_workload(root: Path, output: Path, rate: int, profile: dict) -> tuple[Path, dict]:
    """Sinh workload tái lập theo seed, không ghi đè workload đã khác checksum."""
    count = rate * (profile["warmup_seconds"] + profile["measurement_seconds"])
    return prepare_workload(root, count, profile["seed"], output, allow_replay=True)


def run_row(root: Path, outcome: dict, profile: dict, campaign: str,
            kind: str, repetition: int) -> dict:
    """Lấy metrics run-level từ canonical collector và phân bố Kafka."""
    summary = outcome.get("summary", {})
    run_path = root / "output/experiments" / outcome["run_id"]
    producer = read_csv(run_path / "producer_metrics.csv")
    batches = read_csv(run_path / "batch_metrics.csv")
    counts = [sum(row["status"] == "acknowledged" and row["partition"] == "0"
                  for row in producer)]
    expected = profile["target_rate_messages_per_second"] * profile["measurement_seconds"]
    ack_rate = summary.get("producer_measurement_acknowledged_rate")
    spark_rate = summary.get("spark_measurement_processing_rate")
    return {
        "campaign": campaign, "kind": kind, "rate": profile["target_rate_messages_per_second"],
        "repetition": repetition, "run_id": outcome["run_id"],
        "status": outcome["status"], "error": outcome.get("error"),
        "planned_measurement": expected,
        "measurement_acknowledged": summary.get("producer_measurement_acknowledged_count"),
        "e2e_samples": summary.get("measurement_latency_sample_count"),
        "producer_attempted": summary.get("producer_attempted"),
        "acknowledged": summary.get("producer_acknowledged"),
        "persisted": summary.get("persisted_unique"), "missing": summary.get("missing_valid"),
        "duplicates": summary.get("database_duplicates"),
        "unexpected": summary.get("unexpected_outputs"),
        "spark_failed_batches": summary.get("spark_failed_batches"),
        "producer_error_rate": summary.get("producer_failed", 0) / max(1, summary.get("producer_attempted", 0)),
        "spark_batch_error_rate": summary.get("spark_failed_batches", 0) / max(1, len(batches)),
        "producer_msg_s": ack_rate, "spark_msg_s": spark_rate,
        "database_msg_s": summary.get("database_measurement_completion_rate"),
        "attainment": spark_rate / ack_rate if ack_rate else None,
        "spark_batch_count": summary.get("spark_trigger_execution_batch_count"),
        "mean_batch_size": summary.get("spark_batch_size_mean"),
        "spark_batch_mean_ms": summary.get("spark_trigger_execution_mean"),
        "spark_batch_sd_ms": summary.get("spark_trigger_execution_stddev"),
        "spark_batch_p50_ms": summary.get("spark_trigger_execution_p50"),
        "spark_batch_p95_ms": summary.get("spark_trigger_execution_p95"),
        "spark_batch_p99_ms": summary.get("spark_trigger_execution_p99"),
        "spark_batch_max_ms": summary.get("spark_trigger_execution_max"),
        "boundary_batches": summary.get("spark_trigger_execution_boundary_batch_count"),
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
        "partition_count_json": json.dumps(counts),
        "worker_pids": outcome.get("worker_cache", {}).get("worker_pid_count"),
        "model_loads_after_warmup": outcome.get("worker_cache", {}).get("model_loads_after_warmup"),
    }


def analyze(output: Path) -> None:
    """Tóm tắt completed repetitions theo offered rate, giữ failed trong comparison."""
    path = output / "comparison.csv"
    if not path.exists():
        return
    rows = pd.read_csv(path)
    completed = rows[rows.status.eq("completed")]
    metrics = ["producer_msg_s", "spark_msg_s", "database_msg_s", "attainment",
               "mean_batch_size", "spark_batch_mean_ms", "spark_batch_p95_ms",
               "spark_batch_p99_ms", "application_batch_mean_ms", "e2e_mean_ms",
               "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "input_lag_peak",
               "output_lag_peak", "spark_cpu_mean", "spark_cpu_peak",
               "spark_ram_peak_mib", "drain_seconds", "persisted", "missing",
               "duplicates", "e2e_samples"]
    if len(completed):
        grouped = completed.groupby("rate")[metrics].agg(["mean", "std", "min", "max"])
        grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
        grouped.reset_index().to_csv(output / "load_summary.csv", index=False, encoding="utf-8")
    meta_path = output / "benchmark_metadata.json"
    metadata = json.loads(meta_path.read_text("utf-8"))
    metadata.update({"status": "completed" if len(rows) == 3 * len(metadata["official_rates"]) and rows.status.eq("completed").all() else "incomplete",
                     "official_runs": len(rows), "successful_runs": int(rows.status.eq("completed").sum()),
                     "failed_runs": int(rows.status.eq("failed").sum()),
                     "incomplete_runs": int(rows.status.eq("incomplete").sum()),
                     "run_ids": rows.run_id.tolist()})
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", "utf-8")


def execute(root: Path, args: argparse.Namespace) -> None:
    """Chạy check, pilot, freeze hoặc official tuần tự với workload cô lập."""
    selected = baseline(root)
    if selected["confirmed_model"] != "lr" or selected["confirmation_status"] != "confirmed":
        raise RuntimeError("EXP02-A requires confirmed LR deployment baseline")
    output = campaign_dir(root, args.campaign)
    config = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))["load_testing"]
    if args.phase == "check":
        print(json.dumps({"baseline": selected, "config": config, "campaign": str(output)}, indent=2))
        return
    if args.phase == "analyze":
        analyze(output)
        return
    if args.phase == "freeze":
        pilot_path = output / "pilot.csv"
        if not pilot_path.exists():
            raise RuntimeError("Run pilot rates before freeze")
        pilot_rows = pd.read_csv(pilot_path)
        stable = []
        for rate, group in pilot_rows.groupby("rate"):
            row = group.iloc[-1]
            if (row.status == "completed" and row.producer_msg_s >= .97 * rate and
                    row.spark_msg_s >= .95 * row.producer_msg_s and
                    row.e2e_samples == row.planned_measurement and
                    row.input_lag_final == 0 and row.missing == 0):
                stable.append(int(rate))
        rates = args.rates or stable[:]
        if len(rates) < 3 or any(rate not in stable for rate in rates):
            raise RuntimeError(f"Select at least three pilot-stable rates; stable={stable}")
        workload_paths, workloads = {}, {}
        for rate in rates:
            profile = profile_for(root, rate, pilot=False)
            path, info = build_workload(root, output / "official_workloads" / f"r{rate}", rate, profile)
            workload_paths[str(rate)] = str(path.relative_to(root)).replace("\\", "/")
            workloads[str(rate)] = info
        rng = random.Random(config["seed"])
        schedule = []
        for repetition in range(1, config["repetitions"] + 1):
            block = list(rates)
            rng.shuffle(block)
            schedule.extend({"rate": rate, "repetition": repetition} for rate in block)
        frozen = {"campaign": args.campaign, "baseline": selected,
                  "configuration": config, "official_rates": rates,
                  "workloads": workloads, "workload_paths": workload_paths,
                  "schedule": schedule,
                  "measurement_protocol": "cohort=acknowledged measurement messages with produced_at in [start,end); drain completions included; late emissions excluded",
                  "acceptance": {"measurement_samples": "must equal planned count for completed run", "repetitions": 3}}
        output.mkdir(parents=True, exist_ok=True)
        (output / "frozen_configuration.json").write_text(
            json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", "utf-8")
        metadata = json.loads((output / "benchmark_metadata.json").read_text("utf-8"))
        metadata.update({"official_rates": rates, "official_run_order": schedule,
                         "status": "ready_for_official"})
        (output / "benchmark_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(json.dumps({"status": "frozen", "rates": rates, "order": schedule}))
        return
    if args.phase == "pilot":
        if (output / "frozen_configuration.json").exists():
            raise RuntimeError("Campaign is frozen; create a new campaign for pilots")
        rates = [args.rate] if args.rate else config["pilot_rates"]
    else:
        frozen_path = output / "frozen_configuration.json"
        if not frozen_path.exists():
            raise RuntimeError("Freeze pilot-selected rates before official runs")
        frozen = json.loads(frozen_path.read_text("utf-8"))
        if frozen["baseline"] != selected:
            raise RuntimeError("Frozen model changed")
        for rate, relative_path in frozen["workload_paths"].items():
            path = root / relative_path
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != frozen["workloads"][rate]["sha256"]:
                raise RuntimeError(f"Frozen workload checksum changed for {rate} msg/s")
        rates = frozen["official_rates"]
    command(["docker", "compose", "up", "-d", "kafka", "postgres"], root, timeout=120)
    creds = dotenv_values(root / ".env")
    if args.phase == "official":
        jobs = [(item["rate"], item["repetition"]) for item in frozen["schedule"]]
    elif args.phase == "run":
        jobs = [(args.rate, args.repetition)]
    else:
        jobs = [(rate, 1) for rate in rates]
    for rate, repetition in jobs:
            if args.phase == "run" and not (root / "output/experiments/load_testing" / args.campaign / "frozen_configuration.json").exists():
                raise RuntimeError("Freeze selected rates before manual official runs")
            table = output / ("pilot.csv" if args.phase == "pilot" else "comparison.csv")
            previous = read_csv(table)
            attempted_slot = any(int(x["rate"]) == rate and int(x["repetition"]) == repetition
                                 for x in previous)
            if attempted_slot:
                if args.phase == "official":
                    continue
                raise RuntimeError("This rate/repetition already has an attempt; preserve it and use a new campaign to repeat")
            profile = profile_for(root, rate, pilot=args.phase == "pilot")
            if args.phase == "pilot":
                workload_path, workload_meta = build_workload(
                    root, output / "pilot_workloads" / f"r{rate}", rate, profile)
            else:
                workload_path = root / frozen["workload_paths"][str(rate)]
                workload_meta = frozen["workloads"][str(rate)]
            kind = f"exp02a-{args.campaign}-{args.phase}-r{rate}-rep{repetition}"
            outcome = run_repetition(root, profile, repetition, creds,
                                     workload_path=workload_path, run_kind=kind,
                                     model_name="lr", block=repetition)
            row = run_row(root, outcome, profile, args.campaign, args.phase, repetition)
            append_table(table, row)
            metadata = json.loads((output / "benchmark_metadata.json").read_text("utf-8")) if (output / "benchmark_metadata.json").exists() else {}
            metadata.update({"campaign": args.campaign, "baseline": selected,
                             "configuration": profile, "pilot_workloads": metadata.get("pilot_workloads", {})})
            if args.phase == "pilot":
                metadata["pilot_workloads"][str(rate)] = workload_meta
                metadata["pilot_workload_paths"] = {**metadata.get("pilot_workload_paths", {}), str(rate): str(workload_path.relative_to(root)).replace("\\", "/")}
                metadata["status"] = "pilot_in_progress"
            else:
                metadata["official_run_ids"] = [*metadata.get("official_run_ids", []), outcome["run_id"]]
            run_metadata = json.loads((root / "output/experiments" / outcome["run_id"] / "metadata.json").read_text("utf-8"))
            metadata.setdefault("raw_runs", {})[outcome["run_id"]] = {
                "path": f"output/experiments/{outcome['run_id']}",
                "workload_sha256": run_metadata.get("workload_sha256"),
                "measurement_window": run_metadata.get("measurement_window"),
                "status": outcome["status"],
            }
            (output / "benchmark_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", "utf-8")
            print(json.dumps({"run_id": outcome["run_id"], "rate": rate, "repetition": repetition,
                              "status": outcome["status"], "producer_msg_s": row["producer_msg_s"],
                              "spark_msg_s": row["spark_msg_s"], "e2e_p95_ms": row["e2e_p95_ms"],
                              "input_lag_peak": row["input_lag_peak"]}), flush=True)
            if outcome["status"] == "failed":
                return
    if args.phase == "official":
        analyze(output)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Kiểm tra CLI và tham số rate/repetition."""
    parser = argparse.ArgumentParser(description="EXP02-A controlled streaming load benchmark")
    parser.add_argument("phase", choices=("check", "pilot", "freeze", "run", "official", "analyze"))
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--rate", type=int)
    parser.add_argument("--rates", type=int, nargs="+")
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    if args.phase == "run" and (args.rate is None or args.repetition is None):
        parser.error("run requires --rate and --repetition")
    if args.phase == "pilot" and args.repetition is not None:
        parser.error("pilot uses one repetition")
    return args


if __name__ == "__main__":
    execute(ROOT, parse_arguments())
