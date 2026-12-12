"""Dự đoán từ clean_message; không thực hiện lại preprocessing."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP = {0: "positive", 1: "negative", 2: "neutral"}
MODEL_NAMES = ("lr", "nb", "rf", "visobert", "phobert")


def file_checksum(path: Path) -> str:
    """Tính SHA-256 theo từng khối để không nạp toàn bộ weights vào RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def project_path(path: str | Path) -> Path:
    """Giải quyết đường dẫn tương đối theo project root, độc lập với cwd."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def positive_integer(value: Any, name: str) -> int:
    """Từ chối cấu hình số nguyên không dương, kể cả bool và chuỗi số."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class SentimentPredictor:
    """Nạp một model local một lần và trả kết quả có thể JSON serialize."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        config_path: str | Path = "configs/inference.yaml",
        artifact_root: str | Path | None = None,
        batch_size: int | None = None,
        num_threads: int | None = None,
    ) -> None:
        """Đọc YAML; tham số truyền trực tiếp có ưu tiên cao hơn cấu hình."""
        import yaml

        config = yaml.safe_load(project_path(config_path).read_text("utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Inference configuration must be a mapping")
        model_config = config.get("model")
        inference = config.get("inference")
        if not isinstance(model_config, dict) or not isinstance(inference, dict):
            raise ValueError("Configuration requires model and inference mappings")
        self.model_name = model_config.get("name") if model_name is None else model_name
        if self.model_name not in MODEL_NAMES:
            raise ValueError(f"Unsupported model name: {self.model_name!r}")
        self.device = inference.get("device") if device is None else device
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a non-empty string")
        self.batch_size = positive_integer(
            inference.get("batch_size") if batch_size is None else batch_size,
            "batch_size",
        )
        self.num_threads = positive_integer(
            inference.get("num_threads") if num_threads is None else num_threads,
            "num_threads",
        )
        root = (
            model_config.get("artifact_root")
            if artifact_root is None else artifact_root
        )
        if not isinstance(root, (str, Path)) or not str(root).strip():
            raise ValueError("artifact_root must be a non-empty path")
        self.artifact_dir = project_path(root) / self.model_name
        self.metadata = json.loads(
            (self.artifact_dir / "metadata.json").read_text("utf-8")
        )
        if self.metadata.get("model_name") != self.model_name:
            raise ValueError("Artifact model_name does not match requested model")
        labels = {str(key): value for key, value in LABEL_MAP.items()}
        if self.metadata.get("label_mapping") != labels:
            raise ValueError(
                "Artifact label mapping must be 0=positive, 1=negative, 2=neutral"
            )
        self._verify_files()
        if self.model_name in ("lr", "nb", "rf"):
            self._load_sklearn()
        else:
            self._load_transformer()
        LOGGER.info(
            "Loaded %s on %s from %s",
            self.model_name, self.device, self.artifact_dir,
        )

    def _verify_files(self) -> None:
        """Kiểm tra mọi payload trước khi load; không chỉ kiểm tra file weights."""
        checksums = self.metadata.get("artifact_checksums")
        if not isinstance(checksums, dict) or not checksums:
            raise ValueError("Missing artifact_checksums in metadata")
        required = {"model.joblib"} if self.model_name in ("lr", "nb", "rf") else {
            "model.safetensors", "config.json", "tokenizer_config.json",
        }
        if self.model_name == "visobert":
            required.add("tokenizer.json")
        elif self.model_name == "phobert":
            required.update({"vocab.txt", "bpe.codes"})
        if not required.issubset(checksums):
            raise ValueError("Incomplete artifact checksum inventory")
        for filename, expected in checksums.items():
            path = self.artifact_dir / filename
            if not path.resolve().is_relative_to(self.artifact_dir.resolve()):
                raise ValueError("Artifact filename must stay inside its directory")
            if file_checksum(path) != expected:
                raise ValueError(f"Artifact checksum mismatch: {filename}")

    def _load_sklearn(self) -> None:
        """Nạp pipeline fitted, xác minh classes_ và giới hạn job song song."""
        import joblib
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        from sklearn.utils.validation import check_is_fitted

        if self.device != "cpu":
            raise ValueError("Scikit-learn artifacts support device='cpu' only")
        self.model = joblib.load(self.artifact_dir / "model.joblib")
        expected = {
            "lr": LogisticRegression, "nb": MultinomialNB,
            "rf": RandomForestClassifier,
        }
        if not isinstance(self.model, Pipeline):
            raise ValueError("Expected a fitted scikit-learn Pipeline")
        classifier = self.model.named_steps.get("classifier")
        if not isinstance(classifier, expected[self.model_name]):
            raise ValueError("Classifier does not match the requested model family")
        check_is_fitted(classifier)
        classes = self.model.classes_
        valid_type = np.issubdtype(classes.dtype, np.integer)
        if not valid_type or sorted(classes.tolist()) != list(LABEL_MAP):
            raise ValueError(
                "classes_ must contain integer labels 0, 1, 2 exactly once"
            )
        self.classes = [int(label) for label in classes]
        # Chỉ đổi mức song song của bản trong RAM, không đổi tham số đã học.
        for name in self.model.get_params(deep=True):
            if name == "n_jobs" or name.endswith("__n_jobs"):
                self.model.set_params(**{name: self.num_threads})

    def _load_transformer(self) -> None:
        """Nạp tokenizer/weights local và giữ đúng segmentation, truncation đã train."""
        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        selected_device = torch.device(self.device)
        if selected_device.type not in ("cpu", "cuda"):
            raise ValueError("Supported transformer devices: cpu, cuda, cuda:N")
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        # PyTorch quản lý thread ở mức process; dùng cùng cấu hình trong mỗi worker.
        torch.set_num_threads(self.num_threads)
        self.max_length = positive_integer(
            self.metadata.get("max_length"), "max_length",
        )
        transformation = self.metadata.get("model_specific_transformations")
        expected = "none"
        if self.model_name == "phobert":
            expected = "underthesea.word_tokenize(format='text')"
        if transformation != expected or self.metadata.get("truncation") is not True:
            raise ValueError("Unverified transformer input transformation")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.artifact_dir, local_files_only=True,
            use_fast=self.model_name != "phobert", trust_remote_code=False,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.artifact_dir, local_files_only=True,
            use_safetensors=True, trust_remote_code=False,
        )
        id2label = {
            int(key): value.lower()
            for key, value in self.model.config.id2label.items()
        }
        label2id = {
            key.lower(): value
            for key, value in self.model.config.label2id.items()
        }
        if id2label != LABEL_MAP or label2id != {v: k for k, v in LABEL_MAP.items()}:
            raise ValueError(
                "Transformer id2label/label2id do not match the label contract"
            )
        self.classes = list(LABEL_MAP)
        self.model.to(selected_device)
        self.model.eval()
        self.segment = None
        if self.model_name == "phobert":
            from importlib.metadata import distribution
            from underthesea import word_tokenize

            resources = self.metadata.get("segmentation_resources", {})
            if not resources:
                raise ValueError("Missing segmentation resource inventory")
            package = distribution("underthesea")
            for filename, checksum in resources.items():
                if file_checksum(Path(package.locate_file(filename))) != checksum:
                    raise ValueError("Segmentation resource checksum mismatch")
            self.segment = word_tokenize

    def predict(self, clean_message: str) -> dict[str, Any]:
        """Dự đoán một câu đã làm sạch; câu rỗng bị từ chối thay vì gán neutral."""
        return self.predict_batch([clean_message])[0]

    def predict_batch(self, clean_messages: list[str]) -> list[dict[str, Any]]:
        """Dự đoán theo chunk, giữ thứ tự và chỉ transform mỗi chunk một lần."""
        if not isinstance(clean_messages, list):
            raise TypeError("clean_messages must be a list of strings")
        for index, text in enumerate(clean_messages):
            if not isinstance(text, str):
                raise TypeError(f"clean_messages[{index}] must be a string")
            if not text.strip():
                raise ValueError(
                    f"clean_messages[{index}] must not be empty or whitespace-only"
                )
        if not clean_messages:
            return []

        from threadpoolctl import threadpool_limits

        results = []
        with threadpool_limits(limits=self.num_threads):
            for start in range(0, len(clean_messages), self.batch_size):
                texts = clean_messages[start:start + self.batch_size]
                winners = None
                if self.model_name in ("lr", "nb", "rf"):
                    probabilities = self.model.predict_proba(texts)
                else:
                    probabilities, winners = self._transformer_outputs(texts)
                results.extend(self._format_results(probabilities, winners))
        return results

    def _transformer_outputs(self, texts: list[str]) -> tuple[Any, Any]:
        """Tokenize batch bằng padding động rồi suy luận không lưu gradient."""
        import torch

        if self.segment is not None:
            texts = [self.segment(text, format="text") for text in texts]
        encoded = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
            # Evaluation chọn argmax logits; tránh hòa do softmax làm tròn.
            winners = logits.argmax(dim=-1).cpu().numpy()
            return probabilities, winners

    def _format_results(
        self, probabilities: Any, winners: Any = None,
    ) -> list[dict[str, Any]]:
        """Ánh xạ cột xác suất theo classes_ thực tế, không giả định thứ tự cột."""
        import numpy as np

        if probabilities.ndim != 2 or probabilities.shape[1] != 3:
            raise ValueError("Expected three probability columns")
        if not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("Model returned invalid probabilities")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("Model probabilities do not sum to one")
        results = []
        if winners is None:
            winners = probabilities.argmax(axis=1)
        for row, winner in zip(probabilities, winners):
            winner = int(winner)
            label = self.classes[winner]
            mapped = {
                LABEL_MAP[key]: float(value)
                for key, value in zip(self.classes, row)
            }
            results.append({
                "label": label, "sentiment": LABEL_MAP[label],
                "confidence": float(row[winner]), "probabilities": mapped,
            })
        return results
