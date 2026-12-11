"""Pilot và benchmark streaming có kiểm soát cho năm deployment models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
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


def prepare_workload(root: Path, count: int, seed: int) -> tuple[Path, dict[str, Any]]:
    """Lấy mẫu cố định, cân bằng domain từ raw chat và giữ nguyên message text."""
    output = root / "output/experiments/model_streaming_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "raw_workload.jsonl"
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata_path = output / "workload_metadata.json"
        return path, json.loads(metadata_path.read_text("utf-8"))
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
        if len(unique) < required:
            raise ValueError(f"Not enough unique raw messages for {domain}")
        selected.extend((domain, *row) for row in rng.sample(unique, required))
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
        "domain_distribution": dict(Counter(row[0] for row in selected)),
        "text_length_chars": {"mean": statistics.mean(lengths),
                              "min": min(lengths), "max": max(lengths)},
        "random_seed": seed, "sampling": "uniform without replacement per domain; shuffled",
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


def aggregate_official(root: Path) -> None:
    """Tạo model summary và offline-online table từ đủ official runs."""
    output = root / "output/experiments/model_streaming_benchmark"
    runs = read_csv(output / "comparison.csv")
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
    generate_figures(output)


def generate_figures(output: Path) -> None:
    """Vẽ các so sánh official có số liệu thật và lưu PNG 300 DPI cùng PDF."""
    import matplotlib.pyplot as plt

    rows = read_csv(output / "comparison.csv")
    summary = read_csv(output / "model_summary.csv")
    online = read_csv(output / "offline_online_comparison.csv")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    colors = {"lr": "#1f77b4", "nb": "#ff7f0e", "rf": "#2ca02c",
              "phobert": "#d62728", "visobert": "#9467bd"}

    def save(name: str, figure: Any) -> None:
        """Lưu figure theo định dạng PNG và PDF, đóng figure sau khi ghi."""
        figure.text(.5, .008,
                    f"Fixed raw workload: {profile['workload_messages']} messages, balanced domains; "
                    f"target {profile['target_rate_messages_per_second']} msg/s; "
                    f"{profile['spark_master']}, CPU-only, {profile['spark_memory']} Spark memory; "
                    f"up to {profile['repetitions']} official runs/model",
                    ha="center", fontsize=7)
        figure.tight_layout(rect=(0, .035, 1, 1))
        figure.savefig(figures / f"{name}.png", dpi=300)
        figure.savefig(figures / f"{name}.pdf")
        plt.close(figure)

    models = [row["model"] for row in summary]
    profile = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text("utf-8"))[
        "model_streaming_benchmark"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in models:
        values = [float(row["producer_measurement_acknowledged_rate"]) for row in rows
                  if row["model"] == model and row.get("status") == "completed"
                  and row.get("producer_measurement_acknowledged_rate") not in (None, "")]
        if values:
            ax.errorbar(model, statistics.mean(values),
                        yerr=statistics.stdev(values) if len(values) > 1 else 0,
                        marker="o", color=colors[model], capsize=4)
    ax.set_ylabel("Acknowledged messages/s")
    ax.set_title(f"Official throughput, mean ± SD (n={profile['repetitions']}; target {profile['target_rate_messages_per_second']} msg/s)")
    save("throughput", fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    categories = ("measurement_latency_mean", "measurement_latency_p50",
                  "measurement_latency_p95", "measurement_latency_p99")
    labels = ("Mean", "P50", "P95", "P99")
    x = list(range(len(models)))
    width = .19
    for index, (metric, label) in enumerate(zip(categories, labels)):
        means = [float(next((row[metric + "_mean"] for row in summary if row["model"] == model
                             and row.get(metric + "_mean") not in (None, "")), float("nan"))) for model in models]
        deviations = [float(next((row[metric + "_stddev"] for row in summary if row["model"] == model
                                 and row.get(metric + "_stddev") not in (None, "")), float("nan"))) for model in models]
        ax.bar([position + (index - 1.5) * width for position in x], means, width,
               yerr=deviations, label=label, capsize=3)
    ax.set_xticks(x, models)
    ax.set_ylabel("Measurement cohort E2E latency (ms)")
    ax.set_title("Latency mean and run-level percentiles (mean ± SD)")
    ax.legend()
    save("latency", fig)

    pooled = {model: [] for model in models}
    run_metadata = {}
    for row in rows:
        if row.get("status") != "completed":
            continue
        run_path = ROOT / "output/experiments" / row["run_id"]
        meta_path = run_path / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text("utf-8"))
        window = meta.get("measurement_window", {})
        start, end = window.get("start"), window.get("end")
        if not start or not end:
            continue
        for sample in read_csv(run_path / "latency_metrics.csv"):
            if sample.get("measurement_status") != "valid":
                continue
            produced = sample.get("produced_at", "")
            if start <= produced <= end and sample.get("end_to_end_latency_ms"):
                pooled[row["model"]].append(float(sample["end_to_end_latency_ms"]))
        run_metadata[row["run_id"]] = meta
    fig, ax = plt.subplots(figsize=(9, 5))
    box_models = [model for model in models if pooled[model]]
    if box_models:
        ax.boxplot([pooled[model] for model in box_models], tick_labels=box_models,
                   showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#c6dbef"})
    ax.set_ylabel("E2E latency (ms)")
    ax.set_title("Pooled valid message latency in official measurement windows")
    ax.text(.99, .98, "n = samples per model", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    save("latency_distribution", fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for model in models:
        values = [float(row["spark_amortized_processing_cost"]) for row in rows
                  if row["model"] == model and row.get("status") == "completed"
                  and row.get("spark_amortized_processing_cost") not in (None, "")]
        if values:
            ax.errorbar(model, statistics.mean(values),
                        yerr=statistics.stdev(values) if len(values) > 1 else 0,
                        marker="o", color=colors[model], capsize=4)
    ax.set_ylabel("Spark batch wall time / output (ms/message)")
    ax.set_title("Amortized Spark batch processing cost (mean ± SD)")
    save("processing_cost", fig)

    for metric, title, unit, filename in (
        ("spark-sentiment_cpu_measurement_mean", "Spark CPU usage", "% Docker", "cpu"),
        ("spark-sentiment_memory_measurement_max", "Spark peak RAM", "MiB", "ram"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for model in models:
            values = [float(row[metric]) for row in rows if row["model"] == model
                      and row.get("status") == "completed" and row.get(metric) not in (None, "")]
            if values:
                ax.errorbar(model, statistics.mean(values),
                            yerr=statistics.stdev(values) if len(values) > 1 else 0,
                            marker="o", color=colors[model], capsize=4)
        ax.set_ylabel(unit)
        ax.set_title(f"{title} across official runs (mean ± SD)")
        save(filename, fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for row in rows:
        if row.get("status") != "completed":
            continue
        meta = run_metadata.get(row["run_id"], {})
        start = meta.get("measurement_window", {}).get("start")
        if not start:
            continue
        for kind in ("input", "output"):
            points = []
            for sample in read_csv(ROOT / "output/experiments" / row["run_id"] / "lag_metrics.csv"):
                if sample.get("lag_type") == kind and sample.get("status") == "ok" and sample.get("lag"):
                    seconds = (datetime.fromisoformat(sample["sampled_at"]) -
                               datetime.fromisoformat(start)).total_seconds()
                    if 0 <= seconds <= profile["measurement_seconds"]:
                        points.append((seconds, int(sample["lag"])))
            if points:
                ax.plot([p[0] for p in points], [p[1] for p in points],
                        color=colors[row["model"]], alpha=.45,
                        linestyle="-" if kind == "input" else "--",
                        label=f"{row['model']} {kind} block {row['block']}")
    ax.set_xlabel("Seconds from measurement start")
    ax.set_ylabel("Kafka lag (messages)")
    ax.set_title("Kafka input (solid) and output (dashed) lag during measurement")
    save("kafka_lag_timeseries", fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    completeness = []
    for model in models:
        selected = [row for row in rows if row["model"] == model]
        if not selected:
            continue
        measured = [float(row["persisted_unique"]) / float(row["producer_acknowledged"])
                    for row in selected if row.get("producer_acknowledged") not in (None, "", "0")]
        if measured:
            completeness.append((model, statistics.mean(measured)))
    if completeness:
        ax.bar([item[0] for item in completeness], [item[1] * 100 for item in completeness],
               color=[colors[item[0]] for item in completeness])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Persisted / acknowledged (%)")
    ax.set_title("Message completeness; failed and incomplete runs remain in denominator")
    save("message_completeness", fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    failed = [sum(row["model"] == model and row.get("status") == "failed" for row in rows)
              for model in models]
    incomplete = [sum(row["model"] == model and row.get("status") == "incomplete" for row in rows)
                  for model in models]
    ax.bar(models, failed, label="failed", color="#d62728")
    ax.bar(models, incomplete, bottom=failed, label="incomplete", color="#ffbf00")
    ax.set_ylabel("Official run count")
    ax.set_title("Failed and incomplete official repetitions")
    ax.legend()
    save("run_failures", fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for model in models:
        selected = [row for row in online if row["model_name"] == model and row.get("validation_macro_f1")]
        run = next((row for row in summary if row["model"] == model), None)
        if selected and run and run.get("measurement_latency_p95_mean"):
            ax.scatter(float(run["measurement_latency_p95_mean"]),
                       float(selected[0]["validation_macro_f1"]), color=colors[model], label=model)
            ax.annotate(model, (float(run["measurement_latency_p95_mean"]),
                                float(selected[0]["validation_macro_f1"])))
    ax.set_xlabel("Mean run-level E2E P95 (ms)")
    ax.set_ylabel("Offline validation Macro F1")
    ax.set_title("Offline quality and streaming latency")
    save("macro_f1_vs_p95", fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for model in models:
        selected = next((row for row in online if row["model_name"] == model and row.get("validation_macro_f1")), None)
        run = next((row for row in summary if row["model"] == model), None)
        if selected and run and run.get("producer_measurement_acknowledged_rate_mean"):
            ax.scatter(float(run["producer_measurement_acknowledged_rate_mean"]),
                       float(selected["validation_macro_f1"]), color=colors[model], label=model)
            ax.annotate(model, (float(run["producer_measurement_acknowledged_rate_mean"]),
                                float(selected["validation_macro_f1"])))
    ax.set_xlabel("Producer acknowledged throughput (messages/s)")
    ax.set_ylabel("Offline validation Macro F1")
    ax.set_title("Offline quality and streaming throughput")
    save("macro_f1_vs_throughput", fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for model in models:
        offline = next((row for row in online if row["model_name"] == model
                        and row.get("validation_macro_f1") not in (None, "")), None)
        summary_row = next((row for row in summary if row["model"] == model), None)
        if offline and summary_row and summary_row.get("spark-sentiment_memory_measurement_max_mean") not in (None, ""):
            ram = float(summary_row["spark-sentiment_memory_measurement_max_mean"])
            f1 = float(offline["validation_macro_f1"])
            ax.scatter(ram, f1, color=colors[model])
            ax.annotate(model, (ram, f1))
    ax.set_xlabel("Mean run peak Spark RAM (MiB)")
    ax.set_ylabel("Offline validation Macro F1")
    ax.set_title("Offline quality and peak RAM")
    save("macro_f1_vs_peak_ram", fig)


def run_phase(root: Path, phase: str) -> None:
    """Chạy pilots từng model hoặc ba randomized official blocks tuần tự."""
    config = yaml.safe_load((root / "configs/experiments.yaml").read_text("utf-8"))
    profile = config["model_streaming_benchmark"]
    manifest = json.loads((root / "models/deployment/manifest.json").read_text("utf-8"))
    output = root / "output/experiments/model_streaming_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    workload, workload_info = prepare_workload(root, profile["workload_messages"], profile["seed"])
    profile = {**profile, "workload_seed": profile["seed"],
               "experiment_name": f"model_streaming_{phase}",
               "measurement_seconds": (profile["pilot_measurement_seconds"]
                                        if phase == "pilot" else profile["measurement_seconds"]),
               "runtime_images": {model: ("ytblc-spark-bert:3.5.6-v1"
                   if model in {"phobert", "visobert"} else "ytblc-spark-ml:3.5.6-v1")
                   for model in profile["models"]}}
    if phase == "official":
        frozen = {
            "configuration": profile,
            "model_versions": {name: values["run_id"] for name, values in
                               manifest["models"].items() if name in profile["models"]},
            "workload": workload_info,
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output / "frozen_configuration.json").write_text(
            json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    credentials = dotenv_values(root / ".env")
    command(["docker", "compose", "up", "-d", "kafka", "postgres"], root, timeout=120)
    command(["docker", "exec", "ytblc-kafka", "/opt/kafka/bin/kafka-topics.sh",
             "--bootstrap-server", "localhost:9092", "--list"], root, timeout=60)
    if command(["docker", "exec", "ytblc-postgres", "pg_isready"], root) == "":
        raise RuntimeError("PostgreSQL readiness check returned no result")
    if phase == "official":
        pilot_path = output / "pilot.csv"
        pilots = read_csv(pilot_path)
        completed = {row["model"] for row in pilots if row["status"] == "completed"}
        if completed != set(profile["models"]):
            pilot_models = {row["model"] for row in pilots}
            if pilot_models != set(profile["models"]):
                raise RuntimeError("Official benchmark requires a recorded pilot outcome for every model")
        order_rng = random.Random(profile["seed"])
        orders = []
        for block in range(1, profile["repetitions"] + 1):
            order = list(profile["models"])
            order_rng.shuffle(order)
            orders.append(order)
    else:
        orders = [list(profile["models"])]
    results = []
    table = output / ("pilot.csv" if phase == "pilot" else "comparison.csv")
    if table.exists():
        table.rename(output / f"{table.stem}_previous_{hashlib.sha256(table.read_bytes()).hexdigest()[:8]}.csv")
    for block, order in enumerate(orders, start=1):
        for model in order:
            run = run_repetition(root, profile, block, credentials,
                                 workload_path=workload, run_kind=f"{phase}-{model}",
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
    metadata = {"phase": phase, "configuration": profile, "workload": workload_info,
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
    if phase == "official":
        aggregate_official(root)


def main() -> None:
    """Chạy phase pilot hoặc official bằng workload và artifacts cố định."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "official"))
    args = parser.parse_args()
    run_phase(ROOT, args.phase)


if __name__ == "__main__":
    main()
