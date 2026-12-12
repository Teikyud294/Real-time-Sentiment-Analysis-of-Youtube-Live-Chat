"""Fine-tune ViSoBERT/PhoBERT với dependency cài riêng khi cần."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.metrics import f1_score

from src.training.dataset import fingerprint
from src.training.metrics import LABEL_NAMES, LABELS, evaluate

LOGGER = logging.getLogger(__name__)


def check_dependencies(model_name: str) -> list[str]:
    """Báo package thiếu trước khi tạo tokenizer hoặc model pretrained."""
    packages = ["torch", "transformers"]
    if model_name == "phobert":
        packages.append("underthesea")
    return [name for name in packages if importlib.util.find_spec(name) is None]


def prepare_texts(texts: list[str], model_name: str) -> list[str]:
    """Áp word segmentation chỉ cho PhoBERT, giữ nguyên input của ViSoBERT."""
    if model_name != "phobert":
        return texts
    from underthesea import word_tokenize

    return [word_tokenize(text, format="text") for text in texts]


def predict_batches(model: Any, tokenizer: Any, texts: list[str], model_name: str, device: Any, max_length: int, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Chạy inference theo batch và trả về labels cùng xác suất ba lớp."""
    import torch

    model.eval()
    labels, probabilities = [], []
    prepared = prepare_texts(texts, model_name)
    with torch.inference_mode():
        for start in range(0, len(prepared), batch_size):
            encoded = tokenizer(prepared[start:start + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            probabilities.extend(torch.softmax(logits, dim=-1).cpu().numpy())
            labels.extend(logits.argmax(dim=-1).cpu().numpy())
    return np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)


def benchmark_model(model_dir: Path, tokenizer: Any, model_name: str, texts: list[str], config: dict[str, Any], device: Any) -> list[dict[str, Any]]:
    """Đo tokenization và Transformer prediction cho cấu hình batch đã chọn."""
    import torch
    from transformers import AutoModelForSequenceClassification

    device_name = str(device)
    started = time.perf_counter()
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    loading_seconds = time.perf_counter() - started
    model.eval()
    rows = []
    repetitions = int(config["resources"]["benchmark_repetitions"])
    process = psutil.Process()
    for batch_size in config["bert"][model_name]["benchmark_batch_sizes"]:
        batch_size = int(batch_size)
        durations, processed = [], 0
        process.cpu_percent(interval=None)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(int(config["resources"]["benchmark_warmup"])):
            predict_batches(model, tokenizer, texts[:batch_size], model_name, device, int(config["bert"][model_name]["max_length"]), batch_size)
        for _ in range(repetitions):
            for start in range(0, len(texts), batch_size):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tick = time.perf_counter()
                predict_batches(model, tokenizer, texts[start:start + batch_size], model_name, device, int(config["bert"][model_name]["max_length"]), batch_size)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                durations.append(time.perf_counter() - tick)
                processed += min(batch_size, len(texts) - start)
        elapsed = float(np.sum(durations))
        rows.append({
            "device": device_name, "batch_size": batch_size, "sample_count": len(texts), "repetitions": repetitions,
            "threads": int(config["resources"]["threads"]), "model_loading_seconds": loading_seconds,
            "mean_batch_seconds": float(np.mean(durations)), "p50_batch_seconds": float(np.percentile(durations, 50)),
            "p95_batch_seconds": float(np.percentile(durations, 95)), "p99_batch_seconds": float(np.percentile(durations, 99)),
            "amortized_seconds_per_message": elapsed / max(processed, 1),
            "throughput_messages_per_second": processed / max(elapsed, 1e-12),
            "model_size_bytes": sum(path.stat().st_size for path in model_dir.rglob("*") if path.is_file()),
            "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
            "cpu_percent": process.cpu_percent(interval=None), "ram_rss_bytes": process.memory_info().rss,
        })
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def train_model(model_name: str, config: dict[str, Any], run_id: str, requested_device: str) -> dict[str, Any]:
    """Huấn luyện theo Macro F1 validation, lưu best checkpoint và đánh giá test."""
    missing = check_dependencies(model_name)
    if missing:
        raise RuntimeError(f"Thiếu dependency: {', '.join(missing)}")

    # Tắt tải kernel cộng đồng tự động; fallback PyTorch chuẩn giúp run tái lập và tránh request lặp.
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    import transformers
    import underthesea
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class TextDataset(Dataset):
        """Dataset giữ text và label; tokenizer được gọi theo batch để padding động."""

        def __init__(self, frame: pd.DataFrame, name: str) -> None:
            self.texts = prepare_texts(frame.text.astype(str).tolist(), name)
            self.labels = frame.label.astype(int).to_numpy()

        def __len__(self) -> int:
            """Trả về số mẫu trong split."""
            return len(self.labels)

        def __getitem__(self, index: int) -> tuple[str, int]:
            """Trả text và nhãn của một mẫu."""
            return self.texts[index], int(self.labels[index])

    cfg = config["bert"][model_name]
    torch.set_num_threads(int(config["resources"]["threads"]))
    split_root = Path(config["dataset"]["splits_dir"]) / "in-domain"
    frames = {name: pd.read_csv(split_root / f"{name}.csv", encoding="utf-8") for name in ("train", "validation", "test")}
    texts_for_lengths = prepare_texts(frames["train"].text.astype(str).tolist()[:5000], model_name)
    tokenizer_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], use_fast=model_name != "phobert")
    lengths = [len(ids) for ids in tokenizer(texts_for_lengths, truncation=False, padding=False)["input_ids"]]
    surveyed_length = int(np.percentile(lengths, 95)) if lengths else int(cfg["max_length"])
    max_length = max(8, min(int(cfg["max_length"]), surveyed_length))
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else requested_device
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã chọn CUDA nhưng torch.cuda.is_available() là False")
    seed = int(config["dataset"]["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    label2id = {name: label for label, name in zip(LABELS, LABEL_NAMES)}
    id2label = {label: name for label, name in zip(LABELS, LABEL_NAMES)}
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_id"], num_labels=len(LABELS), id2label=id2label, label2id=label2id).to(device)
    load_seconds = time.perf_counter() - tokenizer_started
    train_data = TextDataset(frames["train"], model_name)
    val_data = TextDataset(frames["validation"], model_name)
    test_data = TextDataset(frames["test"], model_name)

    def collate(batch: list[tuple[str, int]]) -> dict[str, Any]:
        """Tokenize batch dengan padding động để giảm lãng phí bộ nhớ."""
        batch_texts, batch_labels = zip(*batch)
        tokens = tokenizer(list(batch_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        tokens["labels"] = torch.tensor(batch_labels, dtype=torch.long)
        return tokens

    batch_size = int(cfg["batch_size"])
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    validation_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]))
    accumulation = int(cfg["gradient_accumulation_steps"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    artifact_dir = Path(config["output"]["models"]) / model_name / run_id
    run_dir = Path(config["output"]["root"]) / "runs" / run_id
    if artifact_dir.exists() or run_dir.exists():
        raise FileExistsError(f"Run hoặc artifact đã tồn tại: {run_id}")
    artifact_dir.mkdir(parents=True, exist_ok=False)
    history, best_score, best_epoch, best_weights, stale_epochs = [], -1.0, 0, None, 0
    start_training = time.perf_counter()
    for epoch in range(int(cfg["epochs"])):
        model.train()
        train_loss, train_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                output = model(**batch)
                loss = output.loss / accumulation
            scaler.scale(loss).backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_loss += float(loss.detach().item()) * accumulation
            train_batches += 1
        model.eval()
        true_labels, predicted, validation_losses = [], [], []
        with torch.inference_mode():
            for batch in validation_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    output = model(**batch)
                validation_losses.append(float(output.loss.item()))
                true_labels.extend(batch["labels"].cpu().numpy())
                predicted.extend(output.logits.argmax(dim=-1).cpu().numpy())
        score = float(f1_score(true_labels, predicted, labels=LABELS, average="macro", zero_division=0))
        epoch_info = {"epoch": epoch + 1, "training_loss": train_loss / max(train_batches, 1), "validation_loss": float(np.mean(validation_losses)), "validation_macro_f1": score}
        history.append(epoch_info)
        LOGGER.info("%s epoch %d/%d val_macro_f1=%.4f", model_name, epoch + 1, cfg["epochs"], score)
        if score > best_score:
            best_score, best_epoch, stale_epochs = score, epoch + 1, 0
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= int(cfg["patience"]):
                break
    training_seconds = time.perf_counter() - start_training
    if best_weights is None:
        raise RuntimeError("Không có checkpoint validation hợp lệ")
    model.load_state_dict(best_weights)
    model.save_pretrained(artifact_dir, safe_serialization=True)
    tokenizer.save_pretrained(artifact_dir)
    reloaded_model = AutoModelForSequenceClassification.from_pretrained(artifact_dir).to(device)
    reloaded_labels, _ = predict_batches(reloaded_model, tokenizer, frames["validation"].text.astype(str).tolist()[:8], model_name, device, max_length, batch_size)
    reference_labels, _ = predict_batches(model, tokenizer, frames["validation"].text.astype(str).tolist()[:8], model_name, device, max_length, batch_size)
    if not np.array_equal(reference_labels, reloaded_labels):
        raise RuntimeError("Transformer artifact dự đoán khác sau khi save/load")
    del reloaded_model
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    test_true, test_pred, test_probs, test_loss_values = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            test_loss_values.append(float(output.loss.item()))
            test_true.extend(batch["labels"].cpu().numpy())
            test_pred.extend(output.logits.argmax(dim=-1).cpu().numpy())
            test_probs.extend(torch.softmax(output.logits, dim=-1).cpu().numpy())
    test_metrics = evaluate(test_true, test_pred, frames["test"].domain)
    test_metrics["loss"] = float(np.mean(test_loss_values))
    predictions = pd.DataFrame({"sample_id": frames["test"].sample_id, "text": frames["test"].text, "domain": frames["test"].domain, "true_label": test_true, "predicted_label": test_pred, "prob_positive": np.asarray(test_probs)[:, 0], "prob_negative": np.asarray(test_probs)[:, 1], "prob_neutral": np.asarray(test_probs)[:, 2]})
    predictions["confidence"] = np.max(test_probs, axis=1)
    prediction_dir = Path(config["output"]["root"]) / "predictions" / run_id
    prediction_dir.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(prediction_dir / "test_predictions.csv", index=False, encoding="utf-8")
    predictions.loc[predictions.true_label != predictions.predicted_label].to_csv(prediction_dir / "errors.csv", index=False, encoding="utf-8")
    benchmark_texts = frames["test"].text.astype(str).tolist()[:int(config["resources"]["benchmark_sample_limit"])]
    benchmark = benchmark_model(artifact_dir, tokenizer, model_name, benchmark_texts, config, device)
    artifact_files = [path for path in artifact_dir.rglob("*") if path.is_file()]
    checksum = hashlib.sha256()
    for artifact_file in sorted(artifact_files):
        with artifact_file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
    digest = checksum.hexdigest()
    manifest_path = Path(config["dataset"]["splits_dir"]) / "manifest.json"
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = {
        "run_id": run_id, "experiment_id": "transformer", "model": model_name, "variant": "pretrained", "scenario": "in-domain", "held_out_domain": None,
        "split": "fixed-v1", "seed": seed, "split_signature": dataset_manifest["split_fingerprint"], "dataset_version": config["dataset"]["version"],
        "dataset_fingerprint": fingerprint(pd.concat(frames.values())), "training_seconds": training_seconds, "model_loading_seconds": load_seconds,
        "best_epoch": best_epoch, "epochs_trained": len(history), "max_length": max_length, "surveyed_train_p95_tokens": surveyed_length,
        "validation": {"macro_f1": best_score, "loss": history[best_epoch - 1]["validation_loss"]}, "test": test_metrics,
        "history": history, "inference_benchmark": benchmark, "artifact": str(artifact_dir), "artifact_sha256": digest,
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "transformers": transformers.__version__, "underthesea": underthesea.__version__, "device": str(device), "cuda_available": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False, encoding="utf-8")
    (artifact_dir / "metadata.json").write_text(json.dumps({
        "model_name": model_name, "model_version": cfg["model_id"], "run_id": run_id, "framework": "transformers/pytorch", "artifact_format": "safetensors",
        "artifact_sha256": digest, "labels": {str(key): value for key, value in id2label.items()}, "input_contract": {"field": "clean_message", "type": "str", "transformation": "underthesea word_tokenize" if model_name == "phobert" else "none"},
        "output_contract": {"label": "int", "sentiment": "positive|negative|neutral", "confidence": "float", "probabilities": "mapping by sentiment"},
        "dataset_fingerprint": metrics["dataset_fingerprint"], "split_signature": metrics["split_signature"], "preprocessing_version": None,
        "model_configuration": cfg, "validation_metrics": metrics["validation"], "test_metrics": test_metrics, "python": platform.python_version(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(), "max_length": max_length, "model_size_bytes": sum(path.stat().st_size for path in artifact_files),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (artifact_dir / "requirements.txt").write_text(f"torch=={torch.__version__}\ntransformers=={transformers.__version__}\nunderthesea=={underthesea.__version__}\nsafetensors=={__import__('safetensors').__version__}\n", encoding="utf-8")
    return metrics


def main() -> None:
    """Chạy một transformer theo config, hoặc lưu blocker cụ thể khi thiếu package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--model", choices=("visobert", "phobert"), required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    missing = check_dependencies(args.model)
    if missing:
        run_dir = Path(config["output"]["root"]) / "runs" / f"{run_id}_{args.model}_blocked"
        run_dir.mkdir(parents=True, exist_ok=False)
        report = {"run_id": run_id, "model": args.model, "status": "blocked", "missing_dependencies": missing, "reason": "Transformer fine-tuning needs optional dependencies not installed in the current .venv.", "python": platform.python_version(), "model_id": config["bert"][args.model]["model_id"], "next_step": "Install compatible torch and transformers; PhoBERT additionally needs underthesea, then rerun."}
        (run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        raise RuntimeError(f"Transformer training blocked: missing {', '.join(missing)}; report saved to {run_dir / 'metrics.json'}")
    metrics = train_model(args.model, config, run_id, args.device)
    LOGGER.info("%s best validation Macro F1=%.4f", args.model, metrics["validation"]["macro_f1"])


if __name__ == "__main__":
    main()
