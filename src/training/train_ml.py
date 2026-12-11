"""Huấn luyện, đánh giá, benchmark và xuất pipeline TF-IDF scikit-learn."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.metrics import f1_score
import psutil

from src.training.dataset import fingerprint
from src.training.export import predict_batch
from src.training.features import build_pipeline
from src.training.metrics import LABEL_NAMES, LABELS, evaluate
from src.training.models import build_model

LOGGER = logging.getLogger(__name__)
MODEL_NAMES = ("dummy", "lr", "nb", "rf")


def load_config(path: Path) -> dict[str, Any]:
    """Đọc cấu hình YAML dùng chung cho training và benchmark."""
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_splits(path: Path) -> dict[str, pd.DataFrame]:
    """Đọc split cố định; không tự chia lại trong lúc training."""
    frames = {}
    for name in ("train", "validation", "test"):
        file_path = path / f"{name}.csv"
        if not file_path.is_file() or file_path.stat().st_size == 0:
            raise FileNotFoundError(f"Split {file_path} không tồn tại hoặc rỗng. Chạy python -m src.training.dataset trước.")
        frames[name] = pd.read_csv(file_path, encoding="utf-8")
    return frames


def prediction_frame(model: Any, frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Dự đoán theo batch và ánh xạ xác suất theo thứ tự nhãn chuẩn."""
    probabilities = model.predict_proba(frame.text.astype(str))
    classes = np.asarray(model.classes_)
    predicted = classes[np.argmax(probabilities, axis=1)]
    probability_by_label = {int(label): probabilities[:, index] for index, label in enumerate(classes)}
    for label in LABELS:
        if label not in probability_by_label:
            probability_by_label[label] = np.zeros(len(frame), dtype=float)
    result = pd.DataFrame({
        "sample_id": frame.sample_id, "text": frame.text, "domain": frame.domain,
        "true_label": frame.label.astype(int), "predicted_label": predicted.astype(int),
        "prob_positive": probability_by_label[0], "prob_negative": probability_by_label[1], "prob_neutral": probability_by_label[2],
    })
    result["confidence"] = np.max(probabilities, axis=1)
    return result, predicted


def benchmark_inference(model_path: Path, model: Any, texts: list[str], config: dict[str, Any], device: str = "cpu") -> list[dict[str, Any]]:
    """Đo batch latency end-to-end ở tầng model, không gồm tiền xử lý chính."""
    started = time.perf_counter()
    loaded = joblib.load(model_path)
    loading_time = time.perf_counter() - started
    rows = []
    repetitions = int(config["resources"]["benchmark_repetitions"])
    warmup = int(config["resources"]["benchmark_warmup"])
    thread_count = int(config["resources"]["threads"])
    process = psutil.Process()
    for batch_size in config["resources"]["benchmark_batch_sizes"]:
        batch = texts[: min(int(batch_size), len(texts))]
        if not batch:
            continue
        process.cpu_percent(interval=None)
        for _ in range(warmup):
            loaded.predict(batch)
        durations = []
        processed = 0
        for _ in range(repetitions):
            for offset in range(0, len(texts), int(batch_size)):
                started = time.perf_counter()
                loaded.predict(texts[offset: offset + int(batch_size)])
                durations.append(time.perf_counter() - started)
                processed += min(int(batch_size), len(texts) - offset)
        values = np.asarray(durations, dtype=float)
        total_seconds = float(values.sum())
        rows.append({
            "device": device, "batch_size": int(batch_size), "sample_count": len(texts), "repetitions": repetitions,
            "threads": thread_count, "model_loading_seconds": loading_time,
            "mean_batch_seconds": float(values.mean()), "p50_batch_seconds": float(np.percentile(values, 50)),
            "p95_batch_seconds": float(np.percentile(values, 95)), "p99_batch_seconds": float(np.percentile(values, 99)),
            "amortized_seconds_per_message": total_seconds / max(processed, 1),
            "throughput_messages_per_second": processed / max(total_seconds, 1e-12),
            "model_size_bytes": model_path.stat().st_size,
            "cpu_percent": process.cpu_percent(interval=None),
            "ram_rss_bytes": process.memory_info().rss,
        })
    return rows


def run_one(model_name: str, feature_name: str, strategy: str, config: dict[str, Any], args: argparse.Namespace, held_out: str | None = None, overrides: dict[str, Any] | None = None, split_frames: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """Fit một biến thể, chọn theo validation Macro F1 và xuất artifact độc lập."""
    scenario_path = Path(config["dataset"]["splits_dir"])
    if held_out:
        scenario_path = scenario_path / "cross-domain" / held_out
    elif (scenario_path / "in-domain").exists():
        scenario_path = scenario_path / "in-domain"
    if not (scenario_path / "train.csv").exists():
        scenario_path = Path(config["dataset"]["splits_dir"])
    splits = split_frames or load_splits(scenario_path)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.model == "all" or args.experiment in {"ablation", "vocabulary"}:
        run_id = f"{run_id}_{model_name}_{feature_name}_{strategy}"
    if overrides:
        param_tag = "_".join(f"{key}{value}" for key, value in overrides.items())
        run_id = f"{run_id}_{model_name}_{param_tag}"
    if held_out:
        run_id = f"{run_id}_{held_out}"
    run_dir = Path(config["output"]["root"]) / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run id đã tồn tại: {run_dir}")
    run_dir.mkdir(parents=True)
    start = time.perf_counter()
    model = build_pipeline(feature_name, build_model(model_name, config, strategy, overrides), config["features"])
    model.fit(splits["train"].text.astype(str), splits["train"].label.astype(int))
    training_seconds = time.perf_counter() - start
    validation_predictions, validation_y = prediction_frame(model, splits["validation"])
    validation_metrics = evaluate(splits["validation"].label, validation_y, splits["validation"].domain)
    prediction_dir = Path(config["output"]["root"]) / "predictions" / run_id
    prediction_dir.mkdir(parents=True)
    validation_predictions.to_csv(prediction_dir / "validation_predictions.csv", index=False, encoding="utf-8")
    final_metrics = None
    if not args.validation_only:
        test_predictions, test_y = prediction_frame(model, splits["test"])
        final_metrics = evaluate(splits["test"].label, test_y, splits["test"].domain)
        test_predictions.to_csv(prediction_dir / "test_predictions.csv", index=False, encoding="utf-8")
        test_predictions.loc[test_predictions.true_label != test_predictions.predicted_label].to_csv(prediction_dir / "errors.csv", index=False, encoding="utf-8")
    artifact_root = Path(config["output"]["models"]) / f"tfidf_{model_name}" / run_id
    artifact_root.mkdir(parents=True, exist_ok=False)
    artifact_path = artifact_root / "model.joblib"
    joblib.dump(model, artifact_path, compress=3)
    checksum = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    classifier = model.named_steps["classifier"]
    if model_name == "lr":
        convergence = "converged" if int(np.max(classifier.n_iter_)) < int(classifier.max_iter) else "max_iter_reached"
    else:
        convergence = "not_applicable"
    manifest_path = Path(config["dataset"]["splits_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    metrics = {
        "run_id": run_id, "experiment_id": args.experiment, "model": model_name, "variant": f"{feature_name}_{strategy}",
        "scenario": "cross-domain" if held_out else "in-domain", "held_out_domain": held_out, "split": "fixed-v1", "seed": config["dataset"]["seed"],
        "dataset_version": config["dataset"]["version"], "dataset_fingerprint": manifest.get("dataset_fingerprint", fingerprint(pd.concat(splits.values()))),
        "split_signature": (manifest.get("cross_domain", {}).get(held_out, {}).get("split_fingerprint") if held_out else manifest.get("split_fingerprint")),
        "training_seconds": training_seconds, "n_features": int(model.named_steps["features"].transform(splits["validation"].text.astype(str)).shape[1]),
        "vocabulary_size": int(len(model.named_steps["features"].get_feature_names_out())),
        "best_params": classifier.get_params(deep=False), "convergence_status": convergence, "validation": validation_metrics, "test": final_metrics,
        "artifact": str(artifact_path), "artifact_sha256": checksum,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "scikit_learn": sklearn.__version__, "cpu_count": psutil.cpu_count(logical=True), "ram_total_bytes": psutil.virtual_memory().total, "device": "cpu"}, indent=2), encoding="utf-8")
    (artifact_root / "metadata.json").write_text(json.dumps({
        "model_name": model_name, "model_version": sklearn.__version__, "run_id": run_id, "framework": "scikit-learn", "artifact_format": "joblib",
        "artifact_sha256": checksum, "labels": dict(zip(LABELS, LABEL_NAMES)),
        "input_contract": {"field": "clean_message", "type": "str", "note": "Text đã qua PreprocessingPipeline chính."},
        "output_contract": {"label": "int", "sentiment": "positive|negative|neutral", "confidence": "float", "probabilities": "mapping by sentiment"},
        "dataset_fingerprint": metrics["dataset_fingerprint"], "split_signature": metrics["split_signature"],
        "preprocessing_version": None, "feature": feature_name, "class_imbalance": strategy,
        "hyperparameters": classifier.get_params(deep=False), "feature_configuration": config["features"][feature_name] if feature_name != "hybrid" else {"word": config["features"]["word"], "char": config["features"]["char"]},
        "validation_metrics": validation_metrics, "test_metrics": final_metrics,
        "python": platform.python_version(), "scikit_learn": sklearn.__version__, "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_size_bytes": artifact_path.stat().st_size,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (artifact_root / "requirements.txt").write_text(f"scikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\n", encoding="utf-8")
    # Kiểm tra persistence theo cùng một mẫu trước khi coi artifact đã hoàn tất.
    reloaded = joblib.load(artifact_path)
    if not np.array_equal(model.predict(splits["validation"].text.head(20)), reloaded.predict(splits["validation"].text.head(20))):
        raise RuntimeError("Kết quả inference thay đổi sau khi save/load")
    contract_output = predict_batch(reloaded, [str(splits["validation"].text.iloc[0])])
    if len(contract_output) != 1 or abs(sum(contract_output[0]["probabilities"].values()) - 1.0) > 1e-6:
        raise RuntimeError("Artifact không đáp ứng output contract")
    sample_limit = int(config["resources"]["benchmark_sample_limit"])
    benchmark = benchmark_inference(artifact_path, model, splits["test"].text.astype(str).tolist()[:sample_limit], config)
    metrics["inference_benchmark"] = benchmark
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (run_dir / "training.log").write_text(f"model={model_name}\nfeature={feature_name}\nimbalance={strategy}\ntraining_seconds={training_seconds:.6f}\nvalidation_macro_f1={validation_metrics['macro_f1']:.6f}\nartifact={artifact_path}\n", encoding="utf-8")
    LOGGER.info("%s/%s/%s validation macro F1=%.4f; artifact=%s", model_name, feature_name, strategy, validation_metrics["macro_f1"], artifact_path)
    return metrics


def main() -> None:
    """Chạy baseline hoặc ablation tuần tự để giới hạn tài nguyên."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--model", choices=(*MODEL_NAMES, "all"), default="all")
    parser.add_argument("--scenario", default="in-domain", choices=("in-domain", "cross-domain"))
    parser.add_argument("--experiment", choices=("baseline", "ablation", "tune", "vocabulary"), default="baseline")
    parser.add_argument("--feature", choices=("word", "char", "hybrid"))
    parser.add_argument("--imbalance", choices=("none", "balanced"), default="none")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--final-evaluation", action="store_true", help="Tương thích CLI; đánh giá test là mặc định trừ khi dùng --validation-only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.seed is not None:
        config["dataset"]["seed"] = args.seed
    if args.experiment == "tune" and args.scenario != "in-domain":
        parser.error("Hyperparameter tuning is restricted to in-domain validation data.")
    if args.experiment == "vocabulary" and args.scenario != "in-domain":
        parser.error("Vocabulary optimization is restricted to in-domain validation data.")
    models = MODEL_NAMES if args.model == "all" else (args.model,)
    if args.experiment in {"tune", "vocabulary"}:
        frames = load_splits(Path(config["dataset"]["splits_dir"]) / "in-domain")
        search_rows = []
        finalized = []
        for name in models:
            if name == "dummy" and args.experiment == "tune":
                LOGGER.info("dummy không có hyperparameter search hữu ích; bỏ khỏi tuning")
                continue
            scored = []
            if args.experiment == "tune":
                parameter_values = [(config, params, params) for params in {"lr": ({"C": value} for value in config["search"]["lr_C"]), "nb": ({"alpha": value} for value in config["search"]["nb_alpha"]), "rf": ({"n_estimators": value} for value in config["search"]["rf_n_estimators"])}[name]]
            else:
                parameter_values = []
                for min_df in config["search"]["word_min_df"]:
                    candidate_config = copy.deepcopy(config)
                    candidate_config["features"]["word"]["min_df"] = min_df
                    parameter_values.append((candidate_config, {}, {"min_df": min_df}))
            for candidate_config, params, search_params in parameter_values:
                candidate = build_pipeline("word", build_model(name, candidate_config, "none", params), candidate_config["features"])
                started = time.perf_counter()
                candidate.fit(frames["train"].text.astype(str), frames["train"].label.astype(int))
                predicted = candidate.predict(frames["validation"].text.astype(str))
                score = float(f1_score(frames["validation"].label, predicted, labels=LABELS, average="macro", zero_division=0))
                row = {"model": name, "variant": "word_none", "params": json.dumps(search_params, sort_keys=True), "validation_macro_f1": score, "training_seconds": time.perf_counter() - started, "vocabulary_size": len(candidate.named_steps["features"].get_feature_names_out())}
                search_rows.append(row)
                scored.append((score, candidate_config, params))
            _, selected_config, best = max(scored, key=lambda item: item[0])
            finalized.append(run_one(name, "word", "none", selected_config, args, overrides=best, split_frames=frames))
        results = finalized
        result_name = "hyperparameter_results.csv" if args.experiment == "tune" else "vocabulary_optimization.csv"
        search_path = Path(config["output"]["root"]) / "results" / result_name
        search_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(search_rows).to_csv(search_path, mode="a", header=not search_path.exists(), index=False, encoding="utf-8")
        for result in finalized:
            pd.DataFrame([row for row in search_rows if row["model"] == result["model"]]).to_csv(Path(config["output"]["root"]) / "runs" / result["run_id"] / "search_results.csv", index=False, encoding="utf-8")
    else:
        features = [args.feature] if args.feature else (config["search"]["feature_variants"] if args.experiment == "ablation" else [config["features"]["default"]])
        strategies = [args.imbalance] if args.imbalance != "none" or args.experiment != "ablation" else config["imbalance"]["strategies"]
        held_out_domains = (None,) if args.scenario == "in-domain" else tuple(config["dataset"]["sources"])
        split_cache = {held_out: load_splits(Path(config["dataset"]["splits_dir"]) / "cross-domain" / held_out) if held_out else load_splits(Path(config["dataset"]["splits_dir"]) / "in-domain") for held_out in held_out_domains}
        results = [run_one(name, feature, strategy, config, args, held_out, split_frames=split_cache[held_out]) for held_out in held_out_domains for name in models for feature in features for strategy in strategies if not (strategy == "balanced" and name in {"dummy", "nb"})]
    result_root = Path(config["output"]["root"]) / "results"
    result_root.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{"run_id": item["run_id"], "experiment_id": item["experiment_id"], "model": item["model"], "variant": item["variant"], "scenario": item["scenario"], "held_out_domain": item["held_out_domain"], "split": item["split"], "seed": item["seed"], "split_signature": item["split_signature"], "training_seconds": item["training_seconds"], "n_features": item["n_features"], "vocabulary_size": item["vocabulary_size"], "model_size_bytes": Path(item["artifact"]).stat().st_size, **{key: item["validation"][key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")}, **({f"test_{key}": val for key, val in item["test"].items() if isinstance(val, (str, int, float))} if item["test"] else {})} for item in results])
    table.to_csv(result_root / "model_comparison.csv", mode="a", header=not (result_root / "model_comparison.csv").exists(), index=False, encoding="utf-8")
    inference_rows = [{"run_id": item["run_id"], "model": item["model"], **row} for item in results for row in item["inference_benchmark"]]
    pd.DataFrame(inference_rows).to_csv(result_root / "inference_benchmark.csv", mode="a", header=not (result_root / "inference_benchmark.csv").exists(), index=False, encoding="utf-8")
    cross_results = table.loc[table.scenario.eq("cross-domain")]
    if not cross_results.empty:
        cross_results.to_csv(result_root / "cross_domain_results.csv", mode="a", header=not (result_root / "cross_domain_results.csv").exists(), index=False, encoding="utf-8")
    if args.experiment == "ablation":
        table.to_csv(result_root / "feature_ablation.csv", mode="a", header=not (result_root / "feature_ablation.csv").exists(), index=False, encoding="utf-8")
        table.to_csv(result_root / "class_imbalance_results.csv", mode="a", header=not (result_root / "class_imbalance_results.csv").exists(), index=False, encoding="utf-8")
    class_rows = []
    domain_rows = []
    for item in results:
        for split_name in ("validation", "test"):
            metrics = item.get(split_name)
            if not metrics:
                continue
            for sentiment, values in metrics["per_class"].items():
                class_rows.append({"run_id": item["run_id"], "model": item["model"], "scenario": item["scenario"], "split": split_name, "sentiment": sentiment, **values})
            for domain, values in metrics.get("per_domain", {}).items():
                domain_rows.append({"run_id": item["run_id"], "model": item["model"], "split": split_name, "domain": domain, **values})
    pd.DataFrame(class_rows).to_csv(result_root / "per_class_metrics.csv", mode="a", header=not (result_root / "per_class_metrics.csv").exists(), index=False, encoding="utf-8")
    pd.DataFrame(domain_rows).to_csv(result_root / "per_domain_metrics.csv", mode="a", header=not (result_root / "per_domain_metrics.csv").exists(), index=False, encoding="utf-8")
    table[["run_id", "model", "scenario", "training_seconds"]].to_csv(result_root / "training_benchmark.csv", mode="a", header=not (result_root / "training_benchmark.csv").exists(), index=False, encoding="utf-8")
    table[["run_id", "model", "scenario", "n_features", "vocabulary_size", "model_size_bytes"]].to_csv(result_root / "resource_usage.csv", mode="a", header=not (result_root / "resource_usage.csv").exists(), index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
