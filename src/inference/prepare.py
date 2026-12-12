"""Đóng gói bản sao artifact đã có; không fit, tuning hay sửa dữ liệu.

Chạy: python -m src.inference.prepare
Sau đó: python -m pytest tests/test_inference.py -q
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
from pathlib import Path
from typing import Any

from src.inference.predictor import (
    LABEL_MAP, MODEL_NAMES, PROJECT_ROOT, file_checksum, project_path,
)

LOGGER = logging.getLogger(__name__)
ML_PACKAGES = ["numpy", "scipy", "scikit-learn", "joblib"]
BERT_PACKAGES = ["numpy", "torch", "transformers", "tokenizers", "safetensors"]


def read_json(path: Path) -> dict[str, Any]:
    """Đọc metadata UTF-8 từ file có thật; không điền số liệu giả định."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Ghi metadata JSON rõ ràng, giữ nguyên ký tự tiếng Việt."""
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


def select_candidates() -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """Chọn mỗi họ model bằng validation Macro F1 trên cùng split đa miền."""
    dataset = read_json(PROJECT_ROOT / "data/splits/manifest.json")
    choices: dict[str, list[tuple[float, str, Path]]] = {}
    inventory = []
    for path in sorted((PROJECT_ROOT / "models").glob("*/*/metadata.json")):
        metadata = read_json(path)
        if "original_training_run_id" in metadata:
            continue
        name = metadata.get("model_name")
        if name not in MODEL_NAMES:
            continue
        run_id = metadata["run_id"]
        metrics_path = PROJECT_ROOT / "output/training/runs" / run_id / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.is_file() else {}
        score = metrics.get("validation", {}).get("macro_f1")
        eligible = (
            metrics.get("scenario") == "in-domain"
            and metrics.get("held_out_domain") is None
            and metadata.get("split_signature") == dataset["split_fingerprint"]
            and metadata.get("dataset_fingerprint") == dataset["dataset_fingerprint"]
            and isinstance(score, (int, float))
        )
        inventory.append({
            "model_name": name, "run_id": run_id,
            "scenario": metrics.get("scenario"), "validation_macro_f1": score,
            "eligible": eligible,
            "source": path.parent.relative_to(PROJECT_ROOT).as_posix(),
        })
        if eligible:
            choices.setdefault(name, []).append((score, run_id, path.parent))
    selected = {}
    for name, options in choices.items():
        # Khi điểm bằng nhau, ưu tiên run final đã được đặt tên trong training.
        options.sort(key=lambda item: (item[0], "final" in item[1], item[1]))
        selected[name] = options[-1][2]
    return selected, inventory


def dependency_contract(source: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Tách phiên bản ghi lúc train khỏi phiên bản chỉ quan sát được hiện tại."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    recorded = {}
    for line in (source / "requirements.txt").read_text("utf-8").splitlines():
        if line.strip() and not line.startswith(("#", "--")):
            requirement = Requirement(line)
            pins = list(requirement.specifier)
            if len(pins) == 1 and pins[0].operator == "==":
                recorded[canonicalize_name(requirement.name)] = pins[0].version
    required = list(
        ML_PACKAGES if metadata["framework"] == "scikit-learn"
        else BERT_PACKAGES
    )
    if metadata["model_name"] == "phobert":
        required.extend([
            "underthesea", "underthesea-core", "python-crfsuite", *ML_PACKAGES,
        ])
    required.extend(["PyYAML", "threadpoolctl"])
    observed = {}
    # Khóa cả dependency bắc cầu đang dùng; không cài hoặc nâng cấp package.
    pending = required + list(recorded)
    while pending:
        name = canonicalize_name(pending.pop())
        if name in observed:
            continue
        observed[name] = importlib.metadata.version(name)
        for entry in importlib.metadata.requires(name) or []:
            requirement = Requirement(entry)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    mismatches = {
        name: {"training": version, "runtime": observed.get(name)}
        for name, version in recorded.items() if observed.get(name) != version
    }
    historical_required = (
        ML_PACKAGES if metadata["framework"] == "scikit-learn"
        else BERT_PACKAGES
    )
    if metadata["model_name"] == "phobert":
        historical_required = historical_required + [
            "underthesea", "underthesea-core", "python-crfsuite",
        ]
    unknown = sorted(set(historical_required) - set(recorded))
    return {
        "training_recorded": recorded, "runtime_observed": observed,
        "training_versions_unverified": unknown, "version_mismatches": mismatches,
        "training_python": metadata.get("python"),
        "runtime_python": platform.python_version(),
        "status": "MISMATCH" if mismatches else "RUNTIME_VERIFIED",
        "requirements_note": (
            "Pins include observed local runtime versions; missing historical "
            "versions are not asserted as training versions."
        ),
    }


def preprocessing_fingerprint() -> dict[str, Any]:
    """Fingerprint source và dictionary hiện tại; không suy diễn phiên bản tạo CSV."""
    paths = sorted((PROJECT_ROOT / "src/preprocessing").rglob("*.py"))
    paths += sorted((PROJECT_ROOT / "data/dictionaries").glob("*"))
    hashes = {
        p.relative_to(PROJECT_ROOT).as_posix(): file_checksum(p)
        for p in paths if p.is_file()
    }
    payload = json.dumps(hashes, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "training_version": None, "training_alignment_status": "UNVERIFIED",
        "note": (
            "Training dataset manifest does not identify the preprocessing "
            "version. Smoke tests establish API compatibility only."
        ),
        "current_fingerprint_sha256": digest, "current_files_sha256": hashes,
    }


def copy_payload(
    source: Path, destination: Path, metadata: dict[str, Any],
) -> dict[str, str]:
    """Xác minh checksum gốc rồi sao chép nguyên byte; không serialize lại weights."""
    files = sorted(
        p for p in source.iterdir()
        if p.is_file() and p.name not in {"metadata.json", "requirements.txt"}
    )
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    if digest.hexdigest() != metadata["artifact_sha256"]:
        raise ValueError(f"Original checksum mismatch: {source}")
    destination.mkdir(parents=True, exist_ok=False)
    checksums = {}
    for path in files:
        copied = destination / path.name
        shutil.copy2(path, copied)
        checksums[path.name] = file_checksum(copied)
        if checksums[path.name] != file_checksum(path):
            raise ValueError(f"Copy checksum mismatch: {copied}")
    return checksums


def segmentation_resources() -> dict[str, str]:
    """Ghi checksum model CRF đã có trong wheel underthesea, không tải thêm."""
    package = importlib.metadata.distribution("underthesea")
    resources = {}
    for path in package.files or []:
        filename = path.as_posix()
        if "/word_tokenize/models/" in filename and filename.endswith(".bin"):
            resources[filename] = file_checksum(Path(package.locate_file(path)))
    if not resources:
        raise FileNotFoundError("Missing bundled underthesea word segmentation models")
    return resources


def package_candidate(name: str, source: Path, root: Path) -> dict[str, Any]:
    """Tạo metadata deployment từ bằng chứng training và bản sao payload độc lập."""
    original = read_json(source / "metadata.json")
    run_dir = PROJECT_ROOT / "output/training/runs" / original["run_id"]
    metrics = read_json(run_dir / "metrics.json")
    config = read_json(run_dir / "config.json")
    environment = read_json(run_dir / "environment.json")
    dependencies = dependency_contract(source, original)
    destination = root / name
    checksums = copy_payload(source, destination, original)
    is_ml = original["framework"] == "scikit-learn"
    blockers = []
    if dependencies["version_mismatches"]:
        blockers.append("Runtime differs from recorded training dependencies")
    if dependencies["training_python"] != dependencies["runtime_python"]:
        blockers.append("Runtime Python differs from recorded training Python")
    metadata = {
        **original, "model_name": name, "model_version": original["run_id"],
        "pretrained_model_or_framework_version": original["model_version"],
        "original_training_run_id": original["run_id"],
        "original_artifact_path": source.relative_to(PROJECT_ROOT).as_posix(),
        "artifact_filename": "model.joblib" if is_ml else "model.safetensors",
        "artifact_checksums": checksums,
        "checksum_scheme": (
            "SHA-256 of concatenated payload files in filename order; "
            "excludes metadata.json and requirements.txt"
        ),
        "model_size_bytes": sum(
            (destination / filename).stat().st_size for filename in checksums
        ),
        "dependency_versions": dependencies,
        "training_environment": environment,
        "dataset_version": metrics["dataset_version"],
        "training_scenario": metrics["scenario"],
        "hyperparameters": original.get(
            "hyperparameters", original.get("model_configuration"),
        ),
        "feature_extraction_configuration": original.get("feature_configuration"),
        "offline_inference_metrics": metrics.get("inference_benchmark"),
        "input_schema": {
            "clean_message": "non-empty str",
            "clean_messages": "list[str]; empty list returns []",
        },
        "output_schema": original["output_contract"],
        "label_mapping": {str(key): value for key, value in LABEL_MAP.items()},
        "prediction_rule": (
            "argmax probabilities in model class order; first maximum wins"
            if is_ml else "argmax logits in model class order; first maximum wins"
        ),
        "confidence_note": (
            "Probability of predicted label; calibration is not claimed."
        ),
        "preprocessing": preprocessing_fingerprint(),
        "device_requirements": {
            "default": "cpu", "cuda_optional": not is_ml,
            "torch_build": dependencies["runtime_observed"].get("torch"),
            "target_spark": "3.5.6", "target_java": "17",
            "target_runtime_validation": (
                "NOT_RUN; no Docker or Spark execution in this task"
            ),
        },
        "model_specific_transformations": "fitted TF-IDF pipeline" if is_ml else (
            "underthesea.word_tokenize(format='text')" if name == "phobert" else "none"
        ),
        "selection": {
            "metric": "validation.macro_f1", "value": metrics["validation"]["macro_f1"],
            "scope": "same dataset fingerprint and split; in-domain only",
            "best_epoch": metrics.get("best_epoch"), "test_used_for_selection": False,
        },
        "status": "NOT_READY", "validation_status": "NOT_RUN", "blockers": blockers,
    }
    if not is_ml:
        metadata.update({
            "max_length": metrics["max_length"], "truncation": True,
            "padding": "dynamic", "use_fast_tokenizer": name != "phobert",
            "offline_benchmark_max_length": config["bert"][name]["max_length"],
            "offline_benchmark_note": (
                "Historical benchmark used configured max_length, not the "
                "surveyed training/evaluation limit. Do not compare these "
                "timings as equivalent workloads."
            ),
        })
    if name == "phobert":
        metadata["segmentation_resources"] = segmentation_resources()
    pins = dependencies["runtime_observed"]
    lines = [
        f"# Python=={platform.python_version()}",
        "# Recorded training pins plus locally observed dependency closure.",
        "# See metadata.json for historical versions that remain unverified.",
    ]
    if not is_ml:
        lines.extend([
            "# Preserves the installed training CUDA wheel.",
            "# CPU-only Linux wheels are not validated.",
            "--extra-index-url https://download.pytorch.org/whl/cu130",
        ])
    lines.extend(f"{package}=={version}" for package, version in sorted(pins.items()))
    (destination / "requirements.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8",
    )
    write_json(destination / "metadata.json", metadata)
    LOGGER.info("Packaged %s from %s", name, original["run_id"])
    return {
        "path": name, "run_id": original["run_id"],
        "status": "NOT_READY", "blockers": blockers,
    }


def main() -> None:
    """Đóng gói vào thư mục mới; từ chối ghi đè kết quả đóng gói có sẵn."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", default="models/deployment")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = project_path(args.artifact_root)
    if root.exists():
        raise FileExistsError(f"Deployment root already exists: {root}")
    selected, inventory = select_candidates()
    manifest = {
        "schema_version": 1, "final_model_selected": False,
        "selection_inventory": inventory, "models": {},
        "readiness_policy": (
            "READY requires successful offline tests, pinned and compatible "
            "runtime dependencies, and no mismatch with recorded training "
            "versions. Missing historical pins and preprocessing provenance "
            "are reported separately."
        ),
    }
    root.mkdir(parents=True)
    for name in MODEL_NAMES:
        if name not in selected:
            manifest["models"][name] = {
                "status": "NOT_READY",
                "blockers": ["No eligible in-domain artifact"],
            }
            continue
        manifest["models"][name] = package_candidate(name, selected[name], root)
        write_json(root / "manifest.json", manifest)


if __name__ == "__main__":
    main()
