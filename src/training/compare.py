"""Gom các run đã lưu và xếp hạng theo validation Macro F1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect_results(root: Path) -> pd.DataFrame:
    """Đọc metrics.json từng run và giữ riêng validation với test."""
    rows = []
    for metrics_path in sorted((root / "runs").glob("*/metrics.json")):
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "validation" not in data:
            continue
        keys = ("run_id", "experiment_id", "model", "variant", "scenario", "held_out_domain", "split", "seed", "split_signature", "dataset_version", "dataset_fingerprint", "artifact", "training_seconds", "n_features", "vocabulary_size", "convergence_status")
        row = {key: data.get(key) for key in keys}
        row.update({f"validation_{key}": value for key, value in data["validation"].items() if isinstance(value, (str, int, float))})
        if data.get("test"):
            row.update({f"test_{key}": value for key, value in data["test"].items() if isinstance(value, (str, int, float))})
        if data.get("inference_benchmark"):
            row["inference_p50_seconds"] = data["inference_benchmark"][0]["p50_batch_seconds"]
            row["inference_p95_seconds"] = data["inference_benchmark"][0]["p95_batch_seconds"]
            row["inference_p99_seconds"] = data["inference_benchmark"][0]["p99_batch_seconds"]
            row["inference_throughput_messages_per_second"] = data["inference_benchmark"][0]["throughput_messages_per_second"]
            row["model_size_bytes"] = data["inference_benchmark"][0]["model_size_bytes"]
            row["ram_rss_bytes"] = data["inference_benchmark"][0].get("ram_rss_bytes")
            row["cpu_percent"] = data["inference_benchmark"][0].get("cpu_percent")
            row["gpu_peak_memory_bytes"] = data["inference_benchmark"][0].get("gpu_peak_memory_bytes")
            row["device"] = data["inference_benchmark"][0]["device"]
            row["threads"] = data["inference_benchmark"][0]["threads"]
            row["model_loading_seconds"] = data["inference_benchmark"][0]["model_loading_seconds"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Kiểm tra tính tương thích, rồi xuất bảng xếp hạng và metrics chi tiết."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/training"))
    args = parser.parse_args()
    results = collect_results(args.root)
    if results.empty:
        raise FileNotFoundError(f"Không tìm thấy kết quả training trong {args.root / 'runs'}")
    result_path = args.root / "results" / "model_comparison.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if results["dataset_fingerprint"].dropna().nunique() > 1:
        raise ValueError("Các run dùng fingerprint dataset khác nhau; không thể gộp trực tiếp.")
    grouping = ["scenario", "held_out_domain", "split", "seed"]
    for _, group in results.groupby(grouping, dropna=False):
        if group["split_signature"].dropna().nunique() > 1:
            raise ValueError("Các run trong cùng kịch bản dùng split signature khác nhau.")
    results["pareto_optimal"] = False
    required = {"validation_macro_f1", "inference_p50_seconds"}
    if required.issubset(results.columns):
        candidates = results.dropna(subset=list(required))
        for index, candidate in candidates.iterrows():
            held_out_key = "" if pd.isna(candidate.held_out_domain) else str(candidate.held_out_domain)
            domain_mask = candidates.held_out_domain.fillna("").astype(str).eq(held_out_key)
            peers = candidates.loc[candidates.scenario.eq(candidate.scenario) & domain_mask]
            dominates = ((peers.validation_macro_f1 >= candidate.validation_macro_f1) & (peers.inference_p50_seconds <= candidate.inference_p50_seconds) & ((peers.validation_macro_f1 > candidate.validation_macro_f1) | (peers.inference_p50_seconds < candidate.inference_p50_seconds))).any()
            results.loc[index, "pareto_optimal"] = not bool(dominates)
    results.to_csv(result_path, index=False, encoding="utf-8")
    results.to_json(result_path.with_suffix(".json"), orient="records", indent=2)
    ranked = results.sort_values(["validation_macro_f1", "run_id"], ascending=[False, True]).copy()
    ranked["validation_rank"] = ranked.groupby(["scenario", "held_out_domain"], dropna=False)["validation_macro_f1"].rank(method="min", ascending=False)
    ranked.to_csv(result_path.parent / "model_ranking.csv", index=False, encoding="utf-8")
    cross = results.loc[results.scenario.eq("cross-domain")]
    if not cross.empty:
        cross.to_csv(result_path.parent / "cross_domain_results.csv", index=False, encoding="utf-8")
    ablation = results.loc[results.experiment_id.eq("ablation")].copy()
    if not ablation.empty:
        ablation["macro_f1"] = ablation["validation_macro_f1"]
        ablation.to_csv(result_path.parent / "feature_ablation.csv", index=False, encoding="utf-8")
        ablation.to_csv(result_path.parent / "class_imbalance_results.csv", index=False, encoding="utf-8")
    per_class = []
    per_domain = []
    for metrics_path in (args.root / "runs").glob("*/metrics.json"):
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "validation" in data:
            log_path = metrics_path.parent / "training.log"
            if not log_path.exists():
                log_path.write_text(f"model={data.get('model')}\nrun_id={data.get('run_id')}\ntraining_seconds={data.get('training_seconds')}\nvalidation_macro_f1={data['validation'].get('macro_f1')}\nartifact={data.get('artifact')}\n", encoding="utf-8")
            if data.get("experiment_id") in {"tune", "vocabulary"}:
                source = result_path.parent / ("hyperparameter_results.csv" if data["experiment_id"] == "tune" else "vocabulary_optimization.csv")
                if source.exists():
                    candidates = pd.read_csv(source)
                    candidates.loc[candidates.model.eq(data.get("model"))].to_csv(metrics_path.parent / "search_results.csv", index=False, encoding="utf-8")
        for split_name in ("validation", "test"):
            metrics = data.get(split_name) or {}
            for sentiment, values in metrics.get("per_class", {}).items():
                per_class.append({"run_id": data.get("run_id"), "model": data.get("model"), "scenario": data.get("scenario"), "held_out_domain": data.get("held_out_domain"), "split": split_name, "sentiment": sentiment, **values})
            for domain, values in metrics.get("per_domain", {}).items():
                per_domain.append({"run_id": data.get("run_id"), "model": data.get("model"), "scenario": data.get("scenario"), "split": split_name, "domain": domain, **values})
    if per_class:
        pd.DataFrame(per_class).to_csv(result_path.parent / "per_class_metrics.csv", index=False, encoding="utf-8")
    if per_domain:
        pd.DataFrame(per_domain).to_csv(result_path.parent / "per_domain_metrics.csv", index=False, encoding="utf-8")
    inference_rows = []
    for metrics_path in (args.root / "runs").glob("*/metrics.json"):
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        inference_rows.extend({"run_id": data.get("run_id"), "model": data.get("model"), **row} for row in data.get("inference_benchmark", []))
    if inference_rows:
        pd.DataFrame(inference_rows).to_csv(result_path.parent / "inference_benchmark.csv", index=False, encoding="utf-8")
    resource_columns = [column for column in ("run_id", "model", "scenario", "device", "threads", "training_seconds", "n_features", "vocabulary_size", "model_size_bytes", "model_loading_seconds", "cpu_percent", "ram_rss_bytes", "gpu_peak_memory_bytes") if column in results]
    results[resource_columns].to_csv(result_path.parent / "resource_usage.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
