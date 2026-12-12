"""Pilot và benchmark streaming có kiểm soát cho năm deployment models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from experiments.common.metrics_collector import read_csv, summarize
from experiments.common.run_manager import command, run_repetition

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {
    "esports": "data/raw/ytb_live_chat_Esport.jsonl",
    "football": "data/raw/ytb_live_chat_Football.jsonl",
    "music": "data/raw/ytb_live_chat_Music.jsonl",
}


def prepare_workload(root: Path, count: int, seed: int,
                     output: Path | None = None,
                     allow_replay: bool = False) -> tuple[Path, dict[str, Any]]:
    """Lấy workload cố định theo domain; lặp nguồn khi được cho phép rõ ràng."""
    output = output or root / "output/experiments/model_streaming_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "raw_workload.jsonl"
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata_path = output / "workload_metadata.json"
        metadata = json.loads(metadata_path.read_text("utf-8"))
        if digest != metadata.get("sha256"):
            raise ValueError("Existing raw workload checksum does not match workload metadata")
        if metadata.get("message_count") != count or metadata.get("random_seed") != seed:
            raise ValueError("Existing workload count or seed differs from requested configuration")
        return path, metadata
    per_domain = count // len(DOMAINS)
    remainder = count % len(DOMAINS)
    rng = random.Random(seed)
    selected = []
    source_counts = {}
    for index, (domain, relative) in enumerate(DOMAINS.items()):
        required = per_domain + int(index < remainder)
        rows = []
        with (root / relative).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                message = row.get("message")
                message_id = row.get("message_id")
                if isinstance(message, str) and message.strip() and message_id:
                    rows.append((message_id, row.get("video_id", ""), message))
        unique = list({message[0]: message for message in rows}.values())
        source_counts[domain] = {"raw_rows": len(rows), "unique_ids": len(unique)}
        if not unique or (len(unique) < required and not allow_replay):
            raise ValueError(f"Not enough unique raw messages for {domain}")
        sampled = []
        while len(sampled) < required:
            sampled.extend(rng.sample(unique, min(len(unique), required - len(sampled))))
        selected.extend((domain, *row) for row in sampled)
    rng.shuffle(selected)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, (domain, source_id, video_id, message) in enumerate(selected):
            stream.write(json.dumps({
                "workload_index": index, "source_message_id": source_id,
                "message_id": f"workload-{index:08d}", "video_id": video_id,
                "domain": domain, "message": message,
            }, ensure_ascii=False) + "\n")
    lengths = [len(row[3]) for row in selected]
    metadata = {
        "source": DOMAINS, "message_count": len(selected),
        "unique_raw_messages": len({row[1] for row in selected}),
        "replayed_instances": len(selected) - len({row[1] for row in selected}),
        "replay_fraction": 1 - len({row[1] for row in selected}) / len(selected),
        "domain_distribution": dict(Counter(row[0] for row in selected)),
        "text_length_chars": {"mean": statistics.mean(lengths),
                              "min": min(lengths), "max": max(lengths)},
        "random_seed": seed, "sampling": "uniform without replacement per domain per cycle; shuffled",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_counts": source_counts,
    }
    (output / "workload_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path, metadata


def offline_metrics(root: Path, model: str, version: str) -> dict[str, Any]:
    """Đọc cùng model/version từ per-class và cross-domain kết quả offline."""
    path = root / "output/training/runs" / version / "metrics.json"
    metric = json.loads(path.read_text("utf-8")) if path.exists() else None
    output: dict[str, Any] = {"model_name": model, "model_version": version,
                              "offline_metrics_status": "available" if metric else
                              "unavailable_exact_version"}
    if metric:
        output["offline_scenario"] = metric.get("scenario")
        output["offline_held_out_domain"] = metric.get("held_out_domain")
        output["cross_domain_metrics_status"] = "unavailable_for_deployed_run" \
            if metric.get("scenario") != "cross-domain" else "available"
        for split in ("validation", "test"):
            values = metric.get(split, {})
            for source, target in (("accuracy", "accuracy"), ("macro_precision", "macro_precision"),
                                   ("macro_recall", "macro_recall"), ("macro_f1", "macro_f1"),
                                   ("weighted_f1", "weighted_f1")):
                output[f"{split}_{target}"] = values.get(source)
            for sentiment, class_name in (("positive", "Positive"),
                                          ("negative", "Negative"),
                                          ("neutral", "Neutral")):
                for field in ("precision", "recall", "f1-score"):
                    value = values.get("per_class", {}).get(class_name, {}).get(field)
                    output[f"{split}_{sentiment}_{field.replace('f1-score', 'f1')}"] = value
        inference = next((row for row in metric.get("inference_benchmark", [])
                          if row.get("batch_size") == 1), None)
        if inference:
            output["offline_inference_device"] = inference.get("device")
            output["offline_inference_batch_size"] = inference.get("batch_size")
            output["offline_inference_p50_seconds"] = inference.get("p50_batch_seconds")
            output["offline_inference_p95_seconds"] = inference.get("p95_batch_seconds")
            output["offline_inference_throughput_messages_per_second"] = inference.get(
                "throughput_messages_per_second")
        output["offline_model_loading_seconds"] = metric.get("model_loading_seconds")
    artifact_dir = root / "models/deployment" / model
    files = [path for path in artifact_dir.rglob("*")
             if path.is_file() and path.name != "metadata.json"]
    output["artifact_size_bytes"] = sum(path.stat().st_size for path in files)
    return output


def aggregate_official(root: Path, output: Path | None = None) -> None:
    """Tổng hợp các official run đã ghi trong campaign được chọn."""
    output = output or root / "output/experiments/model_streaming_benchmark"
    runs = read_csv(output / "comparison.csv")
    comparison_path = output / "comparison.csv"
    backup_path = output / "comparison_before_microbatch_metrics.csv"
    if not backup_path.exists():
        shutil.copy2(comparison_path, backup_path)
    metric_keys = (
        "spark_trigger_execution_batch_count", "spark_trigger_execution_boundary_batch_count",
        "spark_trigger_execution_start_cohort_count", "spark_trigger_execution_mean",
        "spark_trigger_execution_stddev", "spark_trigger_execution_p50",
        "spark_trigger_execution_p95", "spark_trigger_execution_p99",
        "spark_trigger_execution_min", "spark_trigger_execution_max",
        "spark_trigger_execution_start_cohort_mean", "spark_trigger_execution_start_cohort_p95",
        "spark_batch_size_mean", "spark_batch_size_p50", "spark_batch_size_p95",
        "spark_batch_size_max", "application_batch_measurement_count",
        "application_batch_duration_mean", "application_batch_duration_stddev",
        "application_batch_duration_p50", "application_batch_duration_p95",
        "application_batch_duration_p99",
    )
    for row in runs:
        run_path = root / "output/experiments" / row["run_id"]
        run_summary = summarize(run_path)
        row.update({key: run_summary.get(key) for key in metric_keys})
    with comparison_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)
    models = sorted({row["model"] for row in runs})
    metrics = [key for key in runs[0] if key not in {
        "model", "block", "run_id", "status", "error", "model_load_count",
        "preprocessing_load_count", "worker_pid_count", "reused_worker_count",
        "model_reload_within_worker"}]
    summary = []
    online_by_model = {}
    for model in models:
        selected = [row for row in runs if row["model"] == model and row["status"] == "completed"]
        entry = {"model": model, "successful_runs": len(selected),
                 "failed_runs": sum(row["status"] == "failed" for row in runs if row["model"] == model),
                 "incomplete_runs": sum(row["status"] == "incomplete" for row in runs if row["model"] == model)}
        online_by_model[model] = entry.copy()
        for metric in metrics:
            values = [float(row[metric]) for row in selected if row.get(metric) not in (None, "")]
            entry[metric + "_mean"] = statistics.mean(values) if values else None
            entry[metric + "_stddev"] = statistics.stdev(values) if len(values) > 1 else None
            entry[metric + "_min"] = min(values) if values else None
            entry[metric + "_max"] = max(values) if values else None
            entry[metric + "_sample_count"] = len(values)
            if metric in {"producer_measurement_acknowledged_rate",
                          "spark_measurement_processing_rate",
                          "measurement_latency_mean", "measurement_latency_p95",
                          "spark_trigger_execution_mean", "spark_trigger_execution_p95",
                          "spark_trigger_execution_p99", "application_batch_duration_mean",
                          "spark-sentiment_memory_measurement_max"}:
                online_by_model[model][metric] = entry[metric + "_mean"]
        summary.append(entry)
    for name, rows in (("model_summary.csv", summary),
                       ("offline_online_comparison.csv", [])):
        if name == "offline_online_comparison.csv":
            rows = []
            manifest = json.loads((root / "models/deployment/manifest.json").read_text("utf-8"))
            for model in models:
                version = manifest["models"][model]["run_id"]
                rows.append({**offline_metrics(root, model, version), **online_by_model[model]})
        if rows:
            with (output / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    profile = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))[
        "model_streaming_benchmark"]
    manifest = json.loads((root / "models/deployment/manifest.json").read_text("utf-8"))
    runtime_images = {}
    artifacts = {}
    dependencies = {}
    for row in runs:
        path = root / "output/experiments" / row["run_id"] / "metadata.json"
        if path.exists():
            metadata = json.loads(path.read_text("utf-8"))
            runtime_images[row["model"]] = metadata.get("runtime_containers", {})
            artifacts[row["model"]] = {
                "model_version": metadata.get("model_version"),
                "artifact_identifier": metadata.get("artifact_identifier"),
                "artifact_sha256": metadata.get("artifact_sha256"),
                "artifact_size_bytes": metadata.get("artifact_size_bytes"),
            }
            dependencies[row["model"]] = metadata.get("dependency_versions", [])
    (output / "benchmark_metadata.json").write_text(json.dumps({
        "phase": "official",
        "campaign": output.name if output.parent.name == "campaigns" else "legacy_phase39",
        "configuration": profile,
        "model_versions": {name: values.get("run_id") for name, values in manifest["models"].items()},
        "deployment_artifacts": artifacts,
        "runtime_images": runtime_images,
        "dependency_versions": dependencies,
        "official_run_count": len(runs), "successful_runs": sum(r["status"] == "completed" for r in runs),
        "failed_runs": sum(r["status"] == "failed" for r in runs),
        "incomplete_runs": sum(r["status"] == "incomplete" for r in runs),
        "workload": json.loads((output / "workload_metadata.json").read_text("utf-8")),
        "run_order": [{"model": row["model"], "block": row["block"],
                       "run_id": row["run_id"], "status": row["status"],
                       "error": row.get("error") or None} for row in runs],
        "metric_definitions": {
            "producer_measurement_acknowledged_rate": "Kafka acknowledgements in the fixed measurement window / seconds",
            "spark_measurement_processing_rate": "Spark outputs completed in the measurement window / seconds",
            "database_measurement_completion_rate": "Unique database commits in the measurement window / seconds",
            "measurement_latency_*": "Acknowledged measurement-cohort event-to-database-commit latency, milliseconds",
            "spark_trigger_execution_*": "Spark durationMs.triggerExecution statistics in ms/batch; non-empty, successful batches wholly inside the measurement window",
            "spark_trigger_execution_boundary_batch_count": "Non-empty batches overlapping a measurement-window boundary; excluded from the primary latency distribution",
            "application_batch_duration_*": "Application process_batch wall-clock duration in ms/batch, measured separately from Spark triggerExecution",
            "spark_batch_size_*": "Spark numInputRows distribution for successful non-empty batches wholly inside the measurement window",
            "spark_amortized_processing_cost": "Spark batch wall time divided by batch outputs; not per-message latency",
            "CPU": "Docker CPU percent, unnormalized and may exceed 100 percent",
            "online_quality": "Not calculated because raw replay messages have no ground-truth labels",
        },
        "sampling_method": "Seeded, equal-size raw message sample from esports, football and music, shuffled once and replayed in identical order per run",
        "known_limitations": [
            "Docker resource samples are approximately 3.1 seconds apart on this host; observed intervals are recorded per run.",
            "Stage-level preprocessing and inference durations are unavailable when stage_metrics.csv has no samples; batch amortized cost is reported separately.",
            "Online accuracy and F1 are unavailable because replay data has no ground-truth sentiment labels.",
            "Pooled latency samples include only valid events produced within each official measurement window.",
        ],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    generate_report_figures(output)


def generate_report_figures(output: Path) -> None:
    """Tạo tối đa tám biểu đồ PNG để đưa vào báo cáo benchmark."""
    import matplotlib.pyplot as plt

    rows = read_csv(output / "comparison.csv")
    summary = read_csv(output / "model_summary.csv")
    online = read_csv(output / "offline_online_comparison.csv")
    figures = output / "figures"
    if figures.exists() and not (output / "figures_before_microbatch_metrics").exists():
        figures.rename(output / "figures_before_microbatch_metrics")
    figures.mkdir(exist_ok=True)
    colors = {"lr": "#0072B2", "nb": "#E69F00", "rf": "#009E73",
              "phobert": "#D55E00", "visobert": "#CC79A7"}
    models = [row["model"] for row in summary]

    def save(name: str, figure: Any) -> None:
        """Lưu một biểu đồ PNG độ phân giải cao và đóng figure."""
        figure.tight_layout()
        figure.savefig(figures / f"{name}.png", dpi=300, facecolor="white")
        plt.close(figure)

    def values(model: str, key: str) -> list[float]:
        """Lấy các giá trị số hợp lệ của một model và một cột."""
        return [float(row[key]) for row in rows if row.get("model") == model
                and row.get("status") == "completed" and row.get(key) not in (None, "")]

    def mean_sd(model: str, key: str) -> tuple[float, float] | None:
        """Tính trung bình và độ lệch chuẩn giữa các lần chạy."""
        items = values(model, key)
        if not items:
            return None
        return statistics.mean(items), statistics.stdev(items) if len(items) > 1 else 0.0

    fig, ax = plt.subplots(figsize=(9, 5))
    profile = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text("utf-8"))[
        "model_streaming_benchmark"]
    for model in models:
        for key, label, marker in (("spark_measurement_processing_rate", "Spark", "s"),
                                   ("database_measurement_completion_rate", "Database", "^")):
            result = mean_sd(model, key)
            if result:
                mean, sd = result
                ax.errorbar(model, mean, yerr=sd, marker=marker, color=colors[model],
                            capsize=3, label=label if model == models[0] else None)
    ax.set_ylabel("Messages per second")
    ax.axhline(profile["target_rate_messages_per_second"], color="#666666",
               linestyle="--", linewidth=1, label="Offered rate")
    ax.set_title("Streaming throughput (mean ± SD)")
    ax.legend()
    save("01_throughput", fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    width = .36
    for index, (key, label) in enumerate((("spark_trigger_execution_mean", "Mean"),
                                           ("spark_trigger_execution_p95", "P95"))):
        for model_index, model in enumerate(models):
            result = mean_sd(model, key)
            if result:
                mean, sd = result
                ax.bar(model_index + (index - .5) * width, mean, width,
                       yerr=sd, color=colors[model], alpha=.8,
                       label=label if model_index == 0 else None, capsize=3)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("triggerExecution (ms/batch)")
    ax.set_title("Spark batch latency (run mean ± SD; Mean and P95)")
    batch_sizes = [mean_sd(model, "spark_batch_size_mean") for model in models]
    ax.text(.5, .98, "Mean batch size: " + ", ".join(
        f"{model} {size[0]:.0f}" for model, size in zip(models, batch_sizes) if size),
        transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax.legend()
    save("02_spark_batch_latency", fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for key, label, marker in (("measurement_latency_mean", "Mean", "o"),
                               ("measurement_latency_p50", "P50", "s"),
                               ("measurement_latency_p95", "P95", "^"),
                               ("measurement_latency_p99", "P99", "D")):
        means = [mean_sd(model, key) for model in models]
        for i, item in enumerate(means):
            if item:
                ax.errorbar(models[i], item[0], yerr=item[1], marker=marker,
                            capsize=3, label=label if i == 0 else None)
    ax.set_ylabel("Event-to-database-commit latency (ms)")
    ax.set_title("End-to-end measurement cohort latency")
    ax.legend()
    save("03_e2e_latency", fig)

    pooled = {model: [] for model in models}
    for row in rows:
        if row.get("status") != "completed":
            continue
        run_path = ROOT / "output/experiments" / row["run_id"]
        metadata_path = run_path / "metadata.json"
        if not metadata_path.exists():
            continue
        window = json.loads(metadata_path.read_text("utf-8")).get("measurement_window", {})
        start, end = window.get("start"), window.get("end")
        for sample in read_csv(run_path / "latency_metrics.csv"):
            if (start and end and sample.get("measurement_status") == "valid"
                    and start <= sample.get("produced_at", "") <= end
                    and sample.get("end_to_end_latency_ms")):
                pooled[row["model"]].append(float(sample["end_to_end_latency_ms"]))
    fig, ax = plt.subplots(figsize=(9, 5))
    selected = [model for model in models if pooled[model]]
    if selected:
        ax.boxplot([pooled[model] for model in selected], tick_labels=selected,
                   showfliers=False)
    ax.set_ylabel("End-to-end latency (ms)")
    ax.set_title("Pooled valid event latency within measurement windows")
    save("04_latency_distribution", fig)

    completed = [row for row in rows if row.get("status") == "completed"]
    representatives = []
    for model in models:
        model_runs = [row for row in completed if row.get("model") == model
                      and row.get("measurement_latency_mean") not in (None, "")]
        if model_runs:
            median_mean = statistics.median(float(row["measurement_latency_mean"])
                                            for row in model_runs)
            representatives.append(min(model_runs, key=lambda row: abs(
                float(row["measurement_latency_mean"]) - median_mean))
            )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for representative in representatives:
        run_path = ROOT / "output/experiments" / representative["run_id"]
        lag_rows = read_csv(run_path / "lag_metrics.csv")
        metadata_path = run_path / "metadata.json"
        metadata = json.loads(metadata_path.read_text("utf-8")) if metadata_path.exists() else {}
        window = metadata.get("measurement_window", {})
        for ax, kind, title in ((axes[0], "input", "Input lag"),
                                (axes[1], "output", "Output lag")):
            points = []
            for sample in lag_rows:
                if sample.get("lag_type") == kind and sample.get("status") == "ok" and sample.get("lag"):
                    elapsed = (datetime.fromisoformat(sample["sampled_at"]) -
                               datetime.fromisoformat(metadata["start_time"])).total_seconds()
                    points.append((elapsed, int(sample["lag"])))
            if points:
                ax.plot([point[0] for point in points], [point[1] for point in points],
                        color=colors[representative["model"]], label=representative["model"])
            for mark, label in ((window.get("start"), "Measurement start"),
                                (window.get("end"), "Measurement end")):
                if mark:
                    elapsed = (datetime.fromisoformat(mark) -
                               datetime.fromisoformat(metadata["start_time"])).total_seconds()
                    ax.axvline(elapsed, color=colors[representative["model"]],
                               linestyle="--", alpha=.35)
            ax.set_title(title)
            ax.set_xlabel("Elapsed seconds")
            ax.set_ylabel("Lag (messages)")
            ax.legend()
    fig.suptitle("Kafka lag: median-latency representative repetition per model")
    save("05_consumer_lag", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, metric, title, unit in ((axes[0], "spark-sentiment_cpu_measurement_mean", "Spark CPU", "% Docker"),
                                    (axes[1], "spark-sentiment_memory_measurement_max", "Spark peak memory", "MiB")):
        for model in models:
            result = mean_sd(model, metric)
            if result:
                ax.errorbar(model, result[0], yerr=result[1], marker="o",
                            color=colors[model], capsize=3)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.tick_params(axis="x", rotation=25)
    save("06_resource_usage", fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for model in models:
        quality = next((float(item["validation_macro_f1"]) for item in online
                        if item.get("model_name") == model and item.get("validation_macro_f1") not in (None, "")), None)
        latency = mean_sd(model, "spark_trigger_execution_p95")
        if quality is not None and latency:
            ax.scatter(latency[0], quality, color=colors[model], label=model)
            ax.annotate(model, (latency[0], quality))
    ax.set_xlabel("Mean run Spark trigger P95 (ms)")
    ax.set_ylabel("Offline validation Macro F1")
    ax.set_title("Offline quality and Spark batch latency")
    save("07_quality_latency_tradeoff", fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for row in rows:
        if row.get("status") != "completed":
            continue
        run_path = ROOT / "output/experiments" / row["run_id"]
        metadata_path = run_path / "metadata.json"
        if not metadata_path.exists():
            continue
        window = json.loads(metadata_path.read_text("utf-8")).get("measurement_window", {})
        start, end = window.get("start"), window.get("end")
        failed_batches = {item.get("batch_id") for item in read_csv(run_path / "batch_metrics.csv")
                          if item.get("kafka_write_status") == "failed"}
        progress_path = run_path / "spark_progress.jsonl"
        if progress_path.exists():
            with progress_path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        progress = json.loads(line).get("progress", {})
                    except json.JSONDecodeError:
                        continue
                    duration = progress.get("durationMs", {}).get("triggerExecution")
                    timestamp = progress.get("timestamp")
                    size = int(progress.get("numInputRows") or 0)
                    batch_id = str(progress.get("batchId"))
                    if not (duration is not None and size > 0 and batch_id not in failed_batches
                            and timestamp and start and end):
                        continue
                    batch_start = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                    batch_end = batch_start + timedelta(milliseconds=float(duration))
                    if (datetime.fromisoformat(start) <= batch_start
                            and batch_end <= datetime.fromisoformat(end)):
                        ax.scatter(size, float(duration),
                                   color=colors[row["model"]], alpha=.5)
    ax.set_xlabel("Spark input rows per batch")
    ax.set_ylabel("triggerExecution (ms)")
    ax.set_title("Micro-batch size and trigger duration")
    save("08_batch_size_duration", fig)


def run_phase(root: Path, phase: str, model_name: str | None = None,
              block_number: int | None = None, campaign: str | None = None) -> None:
    """Chạy hoặc tổng hợp benchmark trong campaign riêng; pilot có thể chọn model."""
    config = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))
    profile = config["model_streaming_benchmark"]
    manifest = json.loads((root / "models/deployment/manifest.json").read_text("utf-8"))
    if campaign and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", campaign):
        raise ValueError("Campaign must be 1-32 lowercase letters, digits, underscores or hyphens")
    output = (root / "output/experiments/campaigns" / campaign if campaign else
              root / "output/experiments/model_streaming_benchmark")
    output.mkdir(parents=True, exist_ok=True)
    if phase == "aggregate":
        if not (output / "comparison.csv").exists():
            raise FileNotFoundError(f"No comparison.csv in campaign: {output}")
        aggregate_official(root, output)
        return
    workload, workload_info = prepare_workload(root, profile["workload_messages"], profile["seed"], output)
    profile = {**profile, "workload_seed": profile["seed"],
               "experiment_name": f"model_streaming_{campaign + '_' if campaign else ''}{'official' if phase in {'run', 'freeze'} else phase}",
               "measurement_seconds": (profile["pilot_measurement_seconds"]
                                        if phase == "pilot" else profile["measurement_seconds"]),
               "runtime_images": {model: ("ytblc-spark-bert:3.5.6-v1"
                   if model in {"phobert", "visobert"} else "ytblc-spark-ml:3.5.6-v1")
                   for model in profile["models"]}}
    if phase in {"official", "freeze"}:
        if phase == "freeze":
            pilots = read_csv(output / "pilot.csv")
            completed = {row["model"] for row in pilots if row["status"] == "completed"}
            if completed != set(profile["models"]):
                raise RuntimeError("Freeze requires a completed pilot for every configured model")
        frozen = {
            "configuration": profile,
            "model_versions": {name: values["run_id"] for name, values in
                               manifest["models"].items() if name in profile["models"]},
            "workload": workload_info,
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output / "frozen_configuration.json").write_text(
            json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if phase == "freeze":
            print(json.dumps({"status": "frozen", "path": str(output / "frozen_configuration.json"),
                              "workload_sha256": workload_info["sha256"]}, ensure_ascii=False))
            return
    if phase == "run":
        if model_name not in profile["models"] or block_number not in range(1, profile["repetitions"] + 1):
            raise ValueError("Manual run requires a configured model and a valid block number")
        frozen_path = output / "frozen_configuration.json"
        if not frozen_path.exists():
            raise RuntimeError("Run the pilot and freeze configuration before a manual official run")
        frozen = json.loads(frozen_path.read_text("utf-8"))
        current_versions = {name: values["run_id"] for name, values in
                            manifest["models"].items() if name in profile["models"]}
        if frozen["workload"].get("sha256") != workload_info.get("sha256"):
            raise RuntimeError("Current workload checksum differs from the frozen workload")
        if frozen.get("configuration") != profile:
            raise RuntimeError("Current benchmark configuration differs from the frozen configuration")
        if frozen.get("model_versions") != current_versions:
            raise RuntimeError("Current deployment model versions differ from the frozen configuration")
    credentials = dotenv_values(root / ".env")
    command(["docker", "compose", "up", "-d", "kafka", "postgres"], root, timeout=120)
    command(["docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-topics.sh",
             "--bootstrap-server", "localhost:9092", "--list"], root, timeout=60)
    if command(["docker", "exec", "ytblc-postgres", "pg_isready"], root) == "":
        raise RuntimeError("PostgreSQL readiness check returned no result")
    if phase in {"official", "run"}:
        pilot_path = output / "pilot.csv"
        pilots = read_csv(pilot_path)
        completed = {row["model"] for row in pilots if row["status"] == "completed"}
        if completed != set(profile["models"]):
            pilot_models = {row["model"] for row in pilots}
            if pilot_models != set(profile["models"]):
                raise RuntimeError("Official benchmark requires a recorded pilot outcome for every model")
        if phase == "run":
            if not any(row["model"] == model_name and row["status"] == "completed"
                       for row in pilots):
                raise RuntimeError(f"{model_name} must have a completed pilot before manual runs")
            existing = [row for row in read_csv(output / "comparison.csv")
                        if row["model"] == model_name and int(row["block"]) == block_number
                        and row["status"] == "completed"]
            if existing:
                raise RuntimeError(f"{model_name} block {block_number} is already completed")
            orders = [[model_name]]
        else:
            order_rng = random.Random(profile["seed"])
            orders = []
            for _ in range(1, profile["repetitions"] + 1):
                order = list(profile["models"])
                order_rng.shuffle(order)
                orders.append(order)
    else:
        orders = [[model_name]] if model_name else [list(profile["models"])]
    results = []
    table = output / ("pilot.csv" if phase == "pilot" else "comparison.csv")
    if table.exists() and phase not in {"run", "pilot"}:
        table.rename(output / f"{table.stem}_previous_{hashlib.sha256(table.read_bytes()).hexdigest()[:8]}.csv")
    for block, order in enumerate(orders, start=block_number or 1):
        for model in order:
            run = run_repetition(root, profile, block, credentials,
                                 workload_path=workload,
                                 run_kind=f"{campaign + '-' if campaign else ''}{'official' if phase == 'run' else phase}-{model}",
                                 model_name=model, block=block)
            results.append({"model": model, "block": block, **run})
            summary = run.get("summary", {})
            row = {"model": model, "block": block, "run_id": run["run_id"],
                   "status": run["status"], "error": run.get("error"),
                   **{key: summary.get(key) for key in (
                       "producer_acknowledged", "persisted_unique", "missing_valid",
                       "unexpected_outputs", "database_duplicates",
                       "spark_invalid_rows", "spark_failed_batches", "database_rejected",
                       "database_failed", "producer_error_rate", "processing_error_rate",
                       "database_error_rate", "message_loss_rate",
                       "producer_measurement_offered_rate",
                       "producer_measurement_acknowledged_count",
                       "producer_measurement_acknowledged_rate",
                       "spark_measurement_processing_rate",
                       "database_measurement_completion_rate",
                       "spark_processing_rate", "spark_amortized_processing_cost",
                       "spark_trigger_execution_batch_count",
                       "spark_trigger_execution_boundary_batch_count",
                       "spark_trigger_execution_start_cohort_count",
                       "spark_trigger_execution_mean", "spark_trigger_execution_stddev",
                       "spark_trigger_execution_p50", "spark_trigger_execution_p95",
                       "spark_trigger_execution_p99", "spark_trigger_execution_min",
                       "spark_trigger_execution_max",
                       "spark_trigger_execution_start_cohort_mean",
                       "spark_trigger_execution_start_cohort_p95",
                       "spark_batch_size_mean", "spark_batch_size_p50",
                       "spark_batch_size_p95", "spark_batch_size_max",
                       "application_batch_measurement_count",
                       "application_batch_duration_mean", "application_batch_duration_stddev",
                       "application_batch_duration_p50", "application_batch_duration_p95",
                       "application_batch_duration_p99",
                       "measurement_latency_mean", "measurement_latency_p50",
                       "measurement_latency_p95", "measurement_latency_p99",
                       "input_lag_measurement_peak", "output_lag_measurement_peak",
                       "input_lag_final", "output_lag_final", "drain_duration",
                       "spark-sentiment_cpu_measurement_mean",
                       "spark-sentiment_cpu_measurement_p95",
                       "spark-sentiment_cpu_measurement_max",
                       "spark-sentiment_memory_measurement_mean",
                       "spark-sentiment_memory_measurement_p95",
                       "spark-sentiment_memory_measurement_max")},
                   **run.get("worker_cache", {})}
            for service in ("spark-sentiment", "kafka", "postgres-consumer", "postgres"):
                for metric in ("cpu", "memory"):
                    for statistic in ("mean", "p95", "max"):
                        key = f"{service}_{metric}_measurement_{statistic}"
                        row[key] = summary.get(key)
            if not table.exists():
                with table.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
            else:
                with table.open("a", encoding="utf-8", newline="") as stream:
                    csv.DictWriter(stream, fieldnames=list(row), extrasaction="ignore").writerow(row)
            print(json.dumps({"model": model, "block": block,
                              "run_id": run["run_id"], "status": run["status"]},
                             ensure_ascii=False), flush=True)
    image_ids = {}
    for result in results:
        run_meta_path = Path(result.get("run_path", "")) / "metadata.json"
        if run_meta_path.exists():
            run_meta = json.loads(run_meta_path.read_text("utf-8"))
            image_ids[result["model"]] = run_meta.get("runtime_containers", {})
    metadata = {"phase": phase, "campaign": campaign or "legacy_phase39", "configuration": profile, "workload": workload_info,
                "run_order": orders, "models": manifest["models"],
                "resource_allocation": {"spark_cpu": profile["spark_cpus"],
                                        "spark_memory": profile["spark_memory"]},
                "runtime_image_ids": image_ids,
                "runs": [{"model": result["model"], "block": result["block"],
                          "run_id": result["run_id"], "status": result["status"],
                          "error": result.get("error")} for result in results],
                "metric_notes": ["Docker CPU% is unnormalized and may exceed 100%",
                                 "Docker stats observed interval is recorded per run",
                                 "Spark processing cost is amortized batch wall time, not per-message latency",
                                 "Online labels have no ground truth; no online F1 is calculated"]}
    (output / f"{phase}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if phase in {"official", "run"}:
        aggregate_official(root, output)


def main() -> None:
    """Chạy phase được chọn bằng workload và artifacts của campaign."""
    args = parse_arguments()
    run_phase(ROOT, args.phase, args.model, args.block, args.campaign)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Kiểm tra phase, campaign và model/block cho manual run."""
    parser = argparse.ArgumentParser(description="Controlled streaming model benchmark")
    parser.add_argument("phase", choices=("pilot", "freeze", "official", "run", "aggregate"))
    parser.add_argument("--model", choices=("lr", "nb", "rf", "phobert", "visobert"))
    parser.add_argument("--block", type=int, choices=(1, 2, 3))
    parser.add_argument("--campaign", help="Separate output campaign; omit for legacy Phase 3.9 data")
    args = parser.parse_args(argv)
    if args.phase == "run" and (not args.model or not args.block):
        parser.error("Manual run requires --model and --block")
    if args.phase not in {"run", "pilot"} and args.model is not None:
        parser.error("--model is only valid for pilot or manual run")
    if args.phase != "run" and args.block is not None:
        parser.error("--block is only valid for manual run")
    return args


if __name__ == "__main__":
    main()
