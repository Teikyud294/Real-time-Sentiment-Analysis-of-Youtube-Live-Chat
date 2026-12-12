"""Tạo figures từ audit và kết quả đã lưu mà không chạy lại training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

SENTIMENT_COLORS = ["#2A9D8F", "#E76F51", "#8D99AE"]
MODEL_COLORS = {"dummy": "#A0A0A0", "nb": "#457B9D", "lr": "#2A9D8F", "rf": "#E9A23B", "phobert": "#8B5FBF", "visobert": "#D65DB1"}


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Xuất PNG 300 DPI và PDF vector, sau đó giải phóng figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_audit(root: Path, figures: Path) -> None:
    """Vẽ phân bố nhãn và domain từ file audit thực tế."""
    audit = root / "audit" / "label_distribution.csv"
    if not audit.exists():
        return
    data = pd.read_csv(audit)
    if not {"domain", "label", "count"}.issubset(data.columns):
        return
    data["sentiment"] = data.label.map({0: "Positive", 1: "Negative", 2: "Neutral"})
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=data, x="domain", y="count", hue="sentiment", hue_order=["Positive", "Negative", "Neutral"], palette=SENTIMENT_COLORS, ax=ax)
    ax.set(title="Sentiment distribution by domain", xlabel="Domain", ylabel="Samples")
    fig.tight_layout()
    save_figure(fig, figures / "dataset" / "sentiment_by_domain")


def plot_comparison(root: Path, figures: Path) -> None:
    """So sánh validation Macro F1 và throughput theo các run."""
    path = root / "results" / "model_comparison.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    if not {"model", "validation_macro_f1"}.issubset(data.columns):
        return
    if "scenario" in data:
        data = data[data.scenario.eq("in-domain")]
    if "run_id" in data:
        data = data[data.run_id.astype(str).str.startswith("ml01_baseline_")]
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=data, x="model", y="validation_macro_f1", hue="model", palette=MODEL_COLORS, legend=False, ax=ax)
    ax.set(title="Validation Macro F1", xlabel="Model", ylabel="Macro F1", ylim=(0, 1))
    fig.tight_layout()
    save_figure(fig, figures / "comparison" / "validation_macro_f1")
    classification_metrics = ["validation_accuracy", "validation_macro_precision", "validation_macro_recall", "validation_macro_f1", "validation_weighted_f1"]
    if set(classification_metrics).issubset(data.columns):
        long_data = data.melt(id_vars="model", value_vars=classification_metrics, var_name="metric", value_name="score")
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(data=long_data, x="metric", y="score", hue="model", palette=MODEL_COLORS, ax=ax)
        ax.set(title="Baseline classification metrics", xlabel="Metric", ylabel="Validation score", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        save_figure(fig, figures / "comparison" / "classification_metrics")
    class_path = root / "results" / "per_class_metrics.csv"
    if class_path.exists():
        per_class = pd.read_csv(class_path)
        per_class = per_class.loc[per_class.split.eq("validation") & per_class.run_id.astype(str).str.startswith("ml01_baseline_")]
        if not per_class.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.barplot(data=per_class, x="sentiment", y="f1-score", hue="model", palette=MODEL_COLORS, ax=ax)
            ax.set(title="Baseline per-class F1", xlabel="Sentiment", ylabel="Validation F1", ylim=(0, 1))
            fig.tight_layout()
            save_figure(fig, figures / "comparison" / "per_class_f1")
    if "inference_throughput_messages_per_second" in data:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(data["validation_macro_f1"], data["inference_throughput_messages_per_second"], c=[MODEL_COLORS.get(m, "#457B9D") for m in data.model], alpha=0.8)
        ax.set(title="Quality and offline throughput", xlabel="Validation Macro F1", ylabel="Messages per second")
        fig.tight_layout()
        save_figure(fig, figures / "performance" / "quality_throughput")


def plot_confusions(root: Path, figures: Path) -> None:
    """Vẽ confusion matrices từ metrics.json của từng run."""
    for metrics_path in (root / "runs").glob("*/metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not metrics.get("validation"):
            continue
        for split in ("validation", "test"):
            values = metrics.get(split)
            if not values or "confusion_matrix" not in values:
                continue
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(values["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=["Pos", "Neg", "Neu"], yticklabels=["Pos", "Neg", "Neu"], ax=ax)
            ax.set(title=f"{metrics['model']} — {split}", xlabel="Predicted", ylabel="True")
            fig.tight_layout()
            save_figure(fig, figures / "confusion_matrix" / f"{metrics['run_id']}_{split}")
            normalized = values.get("normalized_confusion_matrix")
            if normalized is not None:
                fig, ax = plt.subplots(figsize=(5.5, 4.5))
                sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=["Pos", "Neg", "Neu"], yticklabels=["Pos", "Neg", "Neu"], ax=ax)
                ax.set(title=f"{metrics['model']} — {split} normalized", xlabel="Predicted", ylabel="True")
                fig.tight_layout()
                save_figure(fig, figures / "confusion_matrix" / f"{metrics['run_id']}_{split}_normalized")


def plot_performance(root: Path, figures: Path) -> None:
    """Vẽ throughput và latency theo batch size từ benchmark offline."""
    path = root / "results" / "inference_benchmark.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    required = {"model", "batch_size", "throughput_messages_per_second", "p50_batch_seconds", "p95_batch_seconds", "p99_batch_seconds"}
    if not required.issubset(data.columns):
        return
    if "run_id" in data:
        data = data[data.run_id.astype(str).str.startswith("ml01_baseline_")]
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.lineplot(data=data, x="batch_size", y="throughput_messages_per_second", hue="model", marker="o", palette=MODEL_COLORS, ax=ax)
    ax.set(title="Offline inference throughput", xlabel="Batch size", ylabel="Messages per second")
    fig.tight_layout()
    save_figure(fig, figures / "performance" / "throughput_by_batch")
    latency = data.melt(id_vars=["model", "batch_size"], value_vars=["p50_batch_seconds", "p95_batch_seconds", "p99_batch_seconds"], var_name="percentile", value_name="seconds")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=latency, x="model", y="seconds", hue="percentile", ax=ax)
    ax.set(title="Offline batch latency", xlabel="Model", ylabel="Seconds")
    fig.tight_layout()
    save_figure(fig, figures / "performance" / "latency_percentiles")


def plot_optimization(root: Path, figures: Path) -> None:
    """Vẽ ablation và vocabulary search dựa trên validation results."""
    ablation_path = root / "results" / "feature_ablation.csv"
    if ablation_path.exists():
        data = pd.read_csv(ablation_path)
        if {"variant", "macro_f1"}.issubset(data.columns):
            data = data.assign(feature=data.variant.str.split("_").str[0], strategy=data.variant.str.split("_").str[1])
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.barplot(data=data, x="feature", y="macro_f1", hue="strategy", ax=ax)
            ax.set(title="TF-IDF feature and imbalance ablation", xlabel="Feature mode", ylabel="Validation Macro F1")
            fig.tight_layout()
            save_figure(fig, figures / "optimization" / "feature_ablation")
    vocabulary_path = root / "results" / "vocabulary_optimization.csv"
    if vocabulary_path.exists():
        data = pd.read_csv(vocabulary_path)
        if {"params", "validation_macro_f1"}.issubset(data.columns):
            data["min_df"] = data.params.map(lambda value: json.loads(value).get("min_df"))
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.lineplot(data=data, x="min_df", y="validation_macro_f1", marker="o", ax=ax)
            ax.set(title="Vocabulary pruning search", xlabel="Minimum document frequency", ylabel="Validation Macro F1")
            fig.tight_layout()
            save_figure(fig, figures / "optimization" / "min_df_search")


def plot_cross_domain(root: Path, figures: Path) -> None:
    """Vẽ held-out domain Macro F1 nếu có đủ cross-domain runs."""
    path = root / "results" / "cross_domain_results.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    if not {"model", "held_out_domain", "test_macro_f1"}.issubset(data.columns):
        return
    pivot = data.pivot_table(index="model", columns="held_out_domain", values="test_macro_f1", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set(title="Leave-one-domain-out Macro F1", xlabel="Held-out domain", ylabel="Model")
    fig.tight_layout()
    save_figure(fig, figures / "cross_domain" / "macro_f1_heatmap")
    if "test_accuracy" in data:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=data, x="held_out_domain", y="test_macro_f1", hue="model", palette=MODEL_COLORS, ax=ax)
        ax.set(title="Cross-domain Macro F1 by held-out domain", xlabel="Held-out domain", ylabel="Test Macro F1", ylim=(0, 1))
        fig.tight_layout()
        save_figure(fig, figures / "cross_domain" / "domain_performance")


def plot_resource_comparison(root: Path, figures: Path) -> None:
    """So sánh thời gian train, kích thước model và RAM của baseline."""
    path = root / "results" / "model_comparison.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    data = data.loc[data.run_id.astype(str).str.startswith("ml01_baseline_") & data.scenario.eq("in-domain")]
    for metric, label, filename in (("training_seconds", "Training seconds", "training_time"), ("model_size_bytes", "Model size (bytes)", "model_size"), ("ram_rss_bytes", "RSS memory (bytes)", "ram_usage")):
        if metric not in data:
            continue
        fig, ax = plt.subplots(figsize=(6, 4.3))
        sns.barplot(data=data, x="model", y=metric, hue="model", palette=MODEL_COLORS, legend=False, ax=ax)
        ax.set(title=label, xlabel="Model", ylabel=label)
        fig.tight_layout()
        save_figure(fig, figures / "performance" / filename)


def main() -> None:
    """Chạy toàn bộ visualization khả dụng từ dữ liệu đã xuất."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/training"))
    args = parser.parse_args()
    figures = args.root / "figures"
    sns.set_theme(style="whitegrid", context="paper")
    plot_audit(args.root, figures)
    plot_comparison(args.root, figures)
    plot_confusions(args.root, figures)
    plot_performance(args.root, figures)
    plot_cross_domain(args.root, figures)
    plot_optimization(args.root, figures)
    plot_resource_comparison(args.root, figures)


if __name__ == "__main__":
    main()
