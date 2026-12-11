"""Kiểm thử offline artifact thật và xuất CSV; không huấn luyện model."""

from __future__ import annotations

import csv
import gc
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import numpy as np
import pytest

from src.inference.predictor import (
    LABEL_MAP, MODEL_NAMES, PROJECT_ROOT, SentimentPredictor, file_checksum,
)
from src.inference.prepare import (
    preprocessing_fingerprint, read_json, select_candidates, write_json,
)

ROOT = PROJECT_ROOT / "models/deployment"
REPORT_ROOT = PROJECT_ROOT / "output/inference"
PROBABILITY_COLUMNS = ["prob_positive", "prob_negative", "prob_neutral"]
SMOKE_MESSAGES = [
    ("esports", "onestar cố lênnnn"),
    ("football", "việt nam vàooooo"),
    ("music", "chị hát hay quá 😍"),
]


def deny_network(*args: Any, **kwargs: Any) -> None:
    """Làm test thất bại ngay khi thư viện cố truy cập mạng."""
    raise AssertionError("Network access is forbidden during offline inference tests")


def deny_fit(*args: Any, **kwargs: Any) -> None:
    """Ngăn fit hoặc fit_transform để phát hiện việc huấn luyện ngoài ý muốn."""
    raise AssertionError("Training is forbidden during deployment validation")


@pytest.fixture(autouse=True)
def offline_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chặn network và fit ở mọi test, bao gồm lazy loading segmentation."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(Pipeline, "fit", deny_fit)
    monkeypatch.setattr(Pipeline, "fit_transform", deny_fit)
    monkeypatch.setattr(TfidfVectorizer, "fit", deny_fit)
    monkeypatch.setattr(TfidfVectorizer, "fit_transform", deny_fit)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Ghi kết quả thực đo, giữ mọi cột trạng thái kể cả khi một test lỗi."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def reports() -> Iterator[dict[str, Any]]:
    """Khởi tạo NOT_RUN; cập nhật manifest và CSV từ kết quả test thật."""
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in MODEL_NAMES:
        metadata = read_json(ROOT / name / "metadata.json")
        rows.append({
            "model_name": name,
            "original_artifact_path": metadata["original_artifact_path"],
            "deployment_artifact_path": f"models/deployment/{name}",
            "model_size_bytes": metadata["model_size_bytes"],
            "load_status": "NOT_RUN", "label_mapping_status": "NOT_RUN",
            "checksum_status": "NOT_RUN", "dependency_status": "NOT_RUN",
            "prediction_equivalence_status": "NOT_RUN",
            "saved_evaluation_status": "NOT_RUN", "single_inference_status": "NOT_RUN",
            "batch_inference_status": "NOT_RUN",
            "preprocessing_smoke_status": "NOT_RUN",
            "edge_case_status": "NOT_RUN", "technical_status": "NOT_RUN",
            "overall_status": "NOT_READY", "error_message": "",
        })
    data = {"artifacts": rows, "smoke": []}
    yield data
    write_csv(REPORT_ROOT / "artifact_validation.csv", rows)
    if data["smoke"]:
        write_csv(REPORT_ROOT / "smoke_test_results.csv", data["smoke"])
    manifest = read_json(ROOT / "manifest.json")
    for row in rows:
        name = row["model_name"]
        metadata = read_json(ROOT / name / "metadata.json")
        metadata["status"] = row["overall_status"]
        metadata["validation_status"] = row["technical_status"]
        metadata["validation_result"] = row
        write_json(ROOT / name / "metadata.json", metadata)
        manifest["models"][name].update({
            "status": row["overall_status"],
            "validation_status": row["technical_status"],
            "error_message": row["error_message"],
        })
    write_json(ROOT / "manifest.json", manifest)


def fixed_samples(metadata: dict[str, Any]) -> list[dict[str, str]]:
    """Lấy mẫu cố định từ predictions đã lưu: ba câu/domain và câu dài nhất."""
    source = (
        PROJECT_ROOT / "output/training/predictions"
        / metadata["run_id"] / "test_predictions.csv"
    )
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = []
    for domain in ("esports", "football", "music"):
        selected.extend([row for row in rows if row["domain"] == domain][:3])
    longest = max(rows, key=lambda row: len(row["text"]))
    if longest not in selected:
        selected.append(longest)
    assert len(selected) >= 9
    # Chỉ đọc và đối chiếu membership; không tạo lại hoặc thay đổi split.
    split_path = PROJECT_ROOT / "data/splits/in-domain/test.csv"
    with split_path.open(encoding="utf-8", newline="") as stream:
        split = {row["sample_id"]: row for row in csv.DictReader(stream)}
    for row in selected:
        assert split[row["sample_id"]]["text"] == row["text"]
        assert split[row["sample_id"]]["label"] == row["true_label"]
    return selected


def original_predictions(
    metadata: dict[str, Any], texts: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Dùng artifact gốc và đúng hàm evaluation cũ, không qua Predictor mới."""
    source = PROJECT_ROOT / metadata["original_artifact_path"]
    if metadata["framework"] == "scikit-learn":
        import joblib
        from src.training.export import predict_batch

        model = joblib.load(source / "model.joblib")
        exported = predict_batch(model, texts)
        labels = np.asarray([row["label"] for row in exported])
        probabilities = output_probabilities(exported)
        np.testing.assert_array_equal(labels, model.predict(texts))
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from src.training.train_bert import predict_batches

        torch.set_num_threads(1)
        tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=True, use_fast=metadata["model_name"] != "phobert",
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            source, local_files_only=True,
        )
        labels, probabilities = predict_batches(
            model, tokenizer, texts, metadata["model_name"], torch.device("cpu"),
            metadata["max_length"], batch_size=4,
        )
    del model
    gc.collect()
    return labels, probabilities


def output_probabilities(results: list[dict[str, Any]]) -> np.ndarray:
    """Đưa xác suất JSON về ma trận có thứ tự nhãn chuẩn để so sánh số học."""
    return np.asarray([
        [row["probabilities"][name] for name in LABEL_MAP.values()]
        for row in results
    ])


def assert_output(results: list[dict[str, Any]]) -> None:
    """Kiểm tra schema, kiểu Python thuần và confidence đúng nhãn dự đoán."""
    json.dumps(results, ensure_ascii=False, allow_nan=False)
    for row in results:
        assert set(row) == {"label", "sentiment", "confidence", "probabilities"}
        assert type(row["label"]) is int
        assert type(row["confidence"]) is float
        assert row["sentiment"] == LABEL_MAP[row["label"]]
        assert row["confidence"] == row["probabilities"][row["sentiment"]]
        assert set(row["probabilities"]) == set(LABEL_MAP.values())
        assert all(
            type(value) is float and 0 <= value <= 1
            for value in row["probabilities"].values()
        )
        assert sum(row["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)


def check_edge_cases(predictor: SentimentPredictor) -> None:
    """Kiểm tra policy lỗi thống nhất và văn bản Unicode/ngắn/dài/token emoji."""
    assert predictor.predict_batch([]) == []
    for invalid in ("", " \t\n"):
        with pytest.raises(ValueError, match="empty or whitespace"):
            predictor.predict(invalid)
    for invalid in (None, 1, b"text"):
        with pytest.raises(TypeError, match="string"):
            predictor.predict(invalid)
    with pytest.raises(TypeError, match="list"):
        predictor.predict_batch("not a batch")
    with pytest.raises(ValueError, match=r"\[1\]"):
        predictor.predict_batch(["hợp lệ", " "])
    texts = [
        "ừ", "Việt Nam cố lên", "EMOJI_ADMIRATION",
        "Việt Nam vô địch " * 300,
    ]
    assert_output(predictor.predict_batch(texts))
    if predictor.model_name in ("visobert", "phobert"):
        prepared = texts[-1]
        if predictor.segment:
            prepared = predictor.segment(prepared, format="text")
        encoded = predictor.tokenizer(
            prepared, truncation=True, max_length=predictor.max_length,
        )
        assert len(encoded["input_ids"]) == predictor.max_length


def smoke_tests(predictor: SentimentPredictor, reports: dict[str, Any]) -> None:
    """Chạy pipeline hiện có cho ba domain; không suy luận chất lượng model."""
    from src.preprocessing.pipeline import PreprocessingPipeline

    pipeline = PreprocessingPipeline()
    for domain, raw in SMOKE_MESSAGES:
        record = {
            "model_name": predictor.model_name, "domain": domain,
            "raw_message": raw, "test_status": "FAILED",
        }
        reports["smoke"].append(record)
        clean = pipeline.process(raw, domain)
        result = predictor.predict(clean)
        assert_output([result])
        record.update({
            "clean_message": clean, "predicted_label": result["label"],
            "sentiment": result["sentiment"], "confidence": result["confidence"],
            "prob_positive": result["probabilities"]["positive"],
            "prob_negative": result["probabilities"]["negative"],
            "prob_neutral": result["probabilities"]["neutral"], "test_status": "PASS",
        })


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_artifact_contract(model_name: str, reports: dict[str, Any]) -> None:
    """Xác minh toàn bộ hợp đồng mỗi model rồi ghi trạng thái từ bằng chứng thật."""
    row = next(
        item for item in reports["artifacts"] if item["model_name"] == model_name
    )
    metadata = read_json(ROOT / model_name / "metadata.json")
    try:
        from packaging.requirements import Requirement
        from packaging.specifiers import SpecifierSet

        dependencies = metadata["dependency_versions"]
        assert platform.python_version() == dependencies["runtime_python"]
        assert platform.python_version() == metadata["python"]
        for package, version in dependencies["runtime_observed"].items():
            assert importlib.metadata.version(package) == version, package
            python_spec = importlib.metadata.metadata(package).get("Requires-Python")
            if python_spec:
                assert SpecifierSet(python_spec).contains(platform.python_version())
            for entry in importlib.metadata.requires(package) or []:
                requirement = Requirement(entry)
                marker = requirement.marker
                if marker and not marker.evaluate({"extra": ""}):
                    continue
                installed = importlib.metadata.version(requirement.name)
                assert requirement.specifier.contains(installed), entry
        assert not dependencies["version_mismatches"]
        row["dependency_status"] = (
            "PASS_HISTORICAL_PARTIAL"
            if dependencies["training_versions_unverified"] else "PASS"
        )
        source = PROJECT_ROOT / metadata["original_artifact_path"]
        for filename, checksum in metadata["artifact_checksums"].items():
            assert file_checksum(source / filename) == checksum
            assert file_checksum(ROOT / model_name / filename) == checksum
        row["checksum_status"] = "PASS"
        samples = fixed_samples(metadata)
        texts = [sample["text"] for sample in samples]
        labels, probabilities = original_predictions(metadata, texts)
        predictor = SentimentPredictor(model_name=model_name, batch_size=4)
        row["load_status"] = row["label_mapping_status"] = "PASS"
        started = time.perf_counter()
        results = predictor.predict_batch(texts)
        row["batch_elapsed_seconds"] = time.perf_counter() - started
        assert_output(results)
        actual = output_probabilities(results)
        tolerance = 1e-10 if model_name in ("lr", "nb", "rf") else 1e-5
        np.testing.assert_array_equal([result["label"] for result in results], labels)
        np.testing.assert_allclose(
            actual, probabilities, atol=tolerance, rtol=tolerance,
        )
        # Kiểm tra trực tiếp bản deployment, độc lập logic format của Predictor.
        if model_name in ("lr", "nb", "rf"):
            direct = predictor.model.predict_proba(texts)
            order = [predictor.classes.index(label) for label in LABEL_MAP]
            direct = direct[:, order]
        else:
            import torch
            from src.training.train_bert import predict_batches

            direct_labels, direct = predict_batches(
                predictor.model, predictor.tokenizer, texts, model_name,
                torch.device("cpu"), predictor.max_length, batch_size=4,
            )
            np.testing.assert_array_equal(direct_labels, labels)
        np.testing.assert_allclose(
            actual, direct, atol=tolerance, rtol=tolerance,
        )
        row["prediction_equivalence_status"] = "PASS"
        # So với CSV evaluation đã lưu, gồm sai số GPU -> CPU cho Transformer.
        saved = np.asarray([
            [float(sample[column]) for column in PROBABILITY_COLUMNS]
            for sample in samples
        ])
        np.testing.assert_array_equal(
            labels, [int(sample["predicted_label"]) for sample in samples],
        )
        np.testing.assert_allclose(actual, saved, atol=1e-4, rtol=1e-4)
        row["saved_evaluation_status"] = "PASS"
        singles = [predictor.predict(text) for text in texts]
        np.testing.assert_array_equal([result["label"] for result in singles], labels)
        np.testing.assert_allclose(
            output_probabilities(singles), actual,
            atol=tolerance, rtol=tolerance,
        )
        row["single_inference_status"] = row["batch_inference_status"] = "PASS"
        row["sample_count"] = len(samples)
        row["sample_ids"] = json.dumps([sample["sample_id"] for sample in samples])
        row["max_probability_difference"] = float(
            np.max(np.abs(actual - probabilities))
        )
        row["max_saved_probability_difference"] = float(np.max(np.abs(actual - saved)))
        check_edge_cases(predictor)
        row["edge_case_status"] = "PASS"
        smoke_tests(predictor, reports)
        assert preprocessing_fingerprint() == metadata["preprocessing"]
        row["preprocessing_smoke_status"] = "PASS"
        row["technical_status"] = "PASS"
        row["overall_status"] = "NOT_READY" if metadata["blockers"] else "READY"
        row["error_message"] = "; ".join(metadata["blockers"])
        del predictor
        gc.collect()
    except Exception as error:
        row["technical_status"] = row["overall_status"] = "FAILED"
        row["error_message"] = f"{type(error).__name__}: {error}"
        raise


@pytest.fixture(scope="module")
def lr_predictor() -> SentimentPredictor:
    """Tái sử dụng LR thật cho các kiểm thử cấu hình và hiệu năng gọi API."""
    return SentimentPredictor("lr", batch_size=2)


def test_single_transform_and_model_reuse(lr_predictor: SentimentPredictor) -> None:
    """Mỗi chunk chỉ transform một lần, không gọi predict hay load lại model."""
    import joblib

    features = lr_predictor.model.named_steps["features"]
    with patch.object(features, "transform", wraps=features.transform) as transform:
        with patch.object(
            lr_predictor.model, "predict",
            side_effect=AssertionError("Repeated prediction"),
        ):
            with patch.object(
                joblib, "load", side_effect=AssertionError("Repeated loading"),
            ):
                lr_predictor.predict_batch(["Việt Nam", "hay quá", "trận đấu bắt đầu"])
                assert transform.call_count == 2
                lr_predictor.predict("Việt Nam")
                assert transform.call_count == 3
    from scipy.sparse import issparse

    assert issparse(features.transform(["Việt Nam"]))


def test_probability_column_order_and_ties() -> None:
    """Bắt lỗi nhầm thứ tự classes_ và giữ quy tắc chọn cột đầu khi hòa."""
    predictor = SentimentPredictor.__new__(SentimentPredictor)
    predictor.classes = [2, 0, 1]
    results = predictor._format_results(np.asarray([[0.1, 0.7, 0.2], [0.5, 0.5, 0.0]]))
    assert results[0]["label"] == 0
    assert results[0]["probabilities"] == {
        "neutral": 0.1, "positive": 0.7, "negative": 0.2,
    }
    assert results[1]["label"] == 2
    # Giữ argmax logits nếu xác suất đã làm tròn khiến hai lớp bằng nhau.
    tied = predictor._format_results(
        np.asarray([[0.5, 0.5, 0.0]]), np.asarray([1]),
    )
    assert tied[0]["label"] == 0


@pytest.mark.parametrize("kwargs", [
    {"model_name": "unknown"}, {"batch_size": 0}, {"batch_size": True},
    {"batch_size": "2"}, {"num_threads": -1}, {"device": "cuda"},
    {"device": ""}, {"artifact_root": ""},
])
def test_invalid_configuration(kwargs: dict[str, Any]) -> None:
    """Từ chối cấu hình lỗi, không âm thầm đổi model hoặc ép kiểu."""
    with pytest.raises(ValueError):
        SentimentPredictor(**kwargs)


@pytest.mark.parametrize("contents", ["[]", "model: []\ninference: {}", "null"])
def test_invalid_yaml(tmp_path: Path, contents: str) -> None:
    """Báo cấu hình YAML sai cấu trúc bằng lỗi rõ ràng."""
    path = tmp_path / "invalid.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        SentimentPredictor(config_path=path)


def test_missing_artifact(tmp_path: Path) -> None:
    """Không fallback khi thiếu artifact được yêu cầu."""
    with pytest.raises(FileNotFoundError):
        SentimentPredictor("lr", artifact_root=tmp_path)


def test_corrupt_artifact_and_labels(tmp_path: Path) -> None:
    """Phát hiện checksum và label sai trước khi inference, chỉ sửa bản tạm."""
    destination = tmp_path / "lr"
    shutil.copytree(ROOT / "lr", destination)
    metadata_path = destination / "metadata.json"
    metadata = read_json(metadata_path)
    metadata["label_mapping"]["0"] = "neutral"
    write_json(metadata_path, metadata)
    with pytest.raises(ValueError, match="label mapping"):
        SentimentPredictor("lr", artifact_root=tmp_path)
    metadata["label_mapping"]["0"] = "positive"
    write_json(metadata_path, metadata)
    with (destination / "model.joblib").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        SentimentPredictor("lr", artifact_root=tmp_path)


@pytest.mark.parametrize("model_name", ["lr", "nb", "rf"])
def test_paths_and_lazy_imports(tmp_path: Path, model_name: str) -> None:
    """Process mới xác nhận cwd độc lập và ML không import Torch/Transformers."""
    code = (
        "import sys; "
        "from src.inference import SentimentPredictor; "
        f"p = SentimentPredictor({model_name!r}); p.predict('hello'); "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert not any(n.startswith('src.training') for n in sys.modules)"
    )
    environment = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_candidate_selection_uses_only_original_in_domain_runs() -> None:
    """Đóng gói lại vẫn chọn nguồn training và bỏ mọi bản deployment/cross-domain."""
    selected, inventory = select_candidates()
    assert set(selected) == set(MODEL_NAMES)
    for source in selected.values():
        assert "original_training_run_id" not in read_json(source / "metadata.json")
    assert all(
        not item["eligible"] for item in inventory
        if item["scenario"] == "cross-domain"
    )


def test_yaml_settings_and_overrides(tmp_path: Path) -> None:
    """Đổi model/batch/thread bằng YAML và kiểm tra ưu tiên tham số trực tiếp."""
    config = tmp_path / "inference.yaml"
    config.write_text(
        "model:\n  name: nb\n  artifact_root: models/deployment\n"
        "inference:\n  device: cpu\n  batch_size: 3\n  num_threads: 2\n",
        encoding="utf-8",
    )
    predictor = SentimentPredictor(config_path=config, batch_size=1)
    assert predictor.model_name == "nb"
    assert predictor.batch_size == 1
    assert predictor.num_threads == 2
    assert predictor.device == "cpu"
    assert_output(predictor.predict_batch(["Việt Nam", "EMOJI_ADMIRATION"]))
