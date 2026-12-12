"""Nạp, kiểm định, chia và ghi lại dữ liệu đã tiền xử lý."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

LOGGER = logging.getLogger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    """Đọc YAML cấu hình và trả về các tham số pipeline."""
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """Ghép CSV theo domain, giữ nguyên văn bản đầu vào đã được xử lý."""
    parts = []
    dataset = config["dataset"]
    for domain, source in dataset["sources"].items():
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy dataset: {path}")
        frame = pd.read_csv(path, encoding="utf-8")
        needed = {dataset["text_column"], dataset["label_column"]}
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"{path} thiếu cột: {sorted(missing)}")
        frame = frame.rename(columns={dataset["text_column"]: "text", dataset["label_column"]: "label"})
        if "domain" not in frame:
            frame["domain"] = domain
        elif not frame["domain"].eq(domain).all():
            raise ValueError(f"Domain trong {path} không khớp nguồn {domain}")
        frame["text"] = frame["text"].astype("string")
        frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
        frame["source"] = path.as_posix()
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    invalid = data["text"].isna() | data["text"].str.strip().eq("") | data["label"].isna() | ~data["label"].isin(dataset["labels"])
    if invalid.any():
        raise ValueError(f"Dataset có {int(invalid.sum())} dòng thiếu text hoặc nhãn không hợp lệ")
    data["label"] = data["label"].astype("int64")
    # Nhóm theo nội dung chính xác, không chuẩn hóa dấu câu, emoji hay chữ viết.
    data["group_key"] = data["text"].map(lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    data["sample_id"] = [hashlib.sha256(f"{source}|{index}|{text}|{label}".encode("utf-8")).hexdigest()[:20] for index, (source, text, label) in enumerate(zip(data.source, data.text, data.label))]
    return data


def make_group_splits(data: pd.DataFrame, seed: int, ratios: dict[str, float]) -> dict[str, pd.DataFrame]:
    """Chia theo exact-text group để cùng nội dung không lọt qua các tập."""
    groups = data["group_key"]
    holdout_ratio = ratios["validation"] + ratios["test"]
    first = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_index, holdout_index = next(first.split(data, groups=groups))
    holdout = data.iloc[holdout_index]
    test_share = ratios["test"] / holdout_ratio
    second = GroupShuffleSplit(n_splits=1, test_size=test_share, random_state=seed + 1)
    val_local, test_local = next(second.split(holdout, groups=holdout["group_key"]))
    return {"train": data.iloc[train_index].copy(), "validation": holdout.iloc[val_local].copy(), "test": holdout.iloc[test_local].copy()}


def fingerprint(frame: pd.DataFrame) -> str:
    """Tạo fingerprint ổn định từ text, nhãn và domain của dữ liệu."""
    values = frame[["text", "label", "domain"]].sort_values(["domain", "text", "label"], kind="stable").to_csv(index=False).encode("utf-8")
    return hashlib.sha256(values).hexdigest()


def split_signature(splits: dict[str, pd.DataFrame]) -> str:
    """Tạo signature từ phép gán sample_id vào từng split."""
    assignments = pd.concat([frame[["sample_id"]].assign(split=name) for name, frame in splits.items()])
    payload = assignments.sort_values(["sample_id", "split"], kind="stable").to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_and_split(config: dict[str, Any]) -> dict[str, Any]:
    """Xuất audit, split cố định và manifest có fingerprint."""
    data = load_dataset(config)
    root = Path(config["dataset"]["splits_dir"])
    root.mkdir(parents=True, exist_ok=True)
    splits = make_group_splits(data, config["dataset"]["seed"], config["dataset"]["ratios"])
    in_domain_root = root / "in-domain"
    in_domain_root.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.drop(columns="group_key").to_csv(in_domain_root / f"{name}.csv", index=False, encoding="utf-8")
    conflicts = data.groupby("group_key").agg(labels=("label", "nunique"), rows=("label", "size")).query("labels > 1")
    stats = data.groupby(["domain", "label"], observed=True).size().rename("count").reset_index()
    stats.to_csv(root / "label_distribution.csv", index=False, encoding="utf-8")
    conflicts.to_csv(root / "label_conflicts.csv", encoding="utf-8")
    split_stats = pd.concat([frame.assign(split=name) for name, frame in splits.items()]).groupby(["split", "domain", "label"], observed=True).size().rename("count").reset_index()
    split_stats.to_csv(root / "split_statistics.csv", index=False, encoding="utf-8")
    group_sets = [set(frame.group_key) for frame in splits.values()]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Leakage: exact-text group xuất hiện ở nhiều split")
    manifest = {
        "dataset_version": config["dataset"]["version"], "seed": config["dataset"]["seed"],
        "dataset_fingerprint": fingerprint(data), "split_fingerprint": split_signature(splits),
        "preprocessing_version": None,
        "preprocessing_note": "Không xác định được phiên bản pipeline đã tạo các CSV; dữ liệu được dùng nguyên trạng.",
        "row_count": len(data), "domain_counts": data.domain.value_counts().to_dict(),
        "label_counts": {str(k): int(v) for k, v in data.label.value_counts().sort_index().items()},
        "split_counts": {name: len(frame) for name, frame in splits.items()},
        "exact_text_groups": int(data.group_key.nunique()), "label_conflict_groups": int(len(conflicts)),
        "leakage_policy": "Exact UTF-8 text SHA-256 groups are kept within a single split; no text normalization or deduplication.",
    }
    cross_manifests = {}
    cross_root = root / "cross-domain"
    for held_out in sorted(data.domain.unique()):
        test = data.loc[data.domain.eq(held_out)].copy()
        source = data.loc[~data.domain.eq(held_out) & ~data.group_key.isin(set(test.group_key))].copy()
        splitter = GroupShuffleSplit(n_splits=1, test_size=config["dataset"]["ratios"]["validation"], random_state=config["dataset"]["seed"])
        train_index, validation_index = next(splitter.split(source, groups=source.group_key))
        source_train = source.iloc[train_index]
        source_validation = source.iloc[validation_index]
        domain_dir = cross_root / held_out
        domain_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in {"train": source_train, "validation": source_validation, "test": test}.items():
            frame.drop(columns="group_key").to_csv(domain_dir / f"{name}.csv", index=False, encoding="utf-8")
        cross_manifests[held_out] = {
            "train": len(source_train), "validation": len(source_validation), "test": len(test),
            "excluded_source_duplicates": int(len(data.loc[~data.domain.eq(held_out)]) - len(source)),
            "test_fingerprint": fingerprint(test),
            "split_fingerprint": split_signature({"train": source_train, "validation": source_validation, "test": test}),
        }
    manifest["cross_domain"] = cross_manifests
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit_dir = Path(config["output"]["root"]) / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    data.groupby("domain").size().rename("count").to_csv(audit_dir / "dataset_statistics.csv", encoding="utf-8")
    data.groupby(["domain", "label"], observed=True).size().rename("count").to_csv(audit_dir / "label_distribution.csv", encoding="utf-8")
    conflicts.to_csv(audit_dir / "label_conflicts.csv", encoding="utf-8")
    split_stats.to_csv(audit_dir / "split_statistics.csv", index=False, encoding="utf-8")
    LOGGER.info("Audited %d rows; split counts: %s", len(data), manifest["split_counts"])
    return manifest


def main() -> None:
    """Expose dataset audit and split creation as a module command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    audit_and_split(load_config(args.config))


if __name__ == "__main__":
    main()
