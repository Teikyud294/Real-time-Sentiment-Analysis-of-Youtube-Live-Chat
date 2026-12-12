"""Lấy mẫu Docker stats phía host, không mount Docker socket vào app."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from experiments.common.run_manager import append_csv, utc_now


def memory_mib(text: str) -> float | None:
    """Đổi đơn vị Docker memory usage/limit về MiB."""
    units = {"B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3,
             "kB": 1000, "MB": 1000 ** 2, "GB": 1000 ** 3}
    for unit in sorted(units, key=len, reverse=True):
        if text.endswith(unit):
            return float(text[:-len(unit)].strip()) * units[unit] / 1024 ** 2
    return None


def sample(run_path: Path, containers: list[str]) -> None:
    """Ghi mỗi container thành một hàng; CPU là phần trăm Docker gốc."""
    result = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}", *containers],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    fields = [
        "run_id", "sampled_at", "container_id", "container_name",
        "service_name", "cpu_percent_docker", "memory_usage_mib",
        "memory_limit_mib", "memory_percent", "status",
    ]
    for line in result.stdout.splitlines():
        item = json.loads(line)
        name = item.get("Name", "")
        if name.startswith("metrics-producer-"):
            service = "producer"
        elif name.startswith("metrics-spark-") or "spark-sentiment" in name:
            service = "spark-sentiment"
        elif name.startswith("metrics-db-") or "postgres-consumer" in name:
            service = "postgres-consumer"
        elif name.startswith("metrics-lag-"):
            service = "lag-collector"
        else:
            service = name.removeprefix("ytblc-")
        usage, _, limit = item["MemUsage"].partition("/")
        used_mib, limit_mib = memory_mib(usage.strip()), memory_mib(limit.strip())
        row = {
            "run_id": run_path.name, "sampled_at": utc_now(),
            "container_id": item.get("ID"), "container_name": name,
            "service_name": service,
            "cpu_percent_docker": float(item["CPUPerc"].rstrip("%")),
            "memory_usage_mib": used_mib, "memory_limit_mib": limit_mib,
            "memory_percent": used_mib / limit_mib * 100 if used_mib is not None and limit_mib else None,
            "status": "ok" if used_mib is not None else "unavailable_memory_unit",
        }
        append_csv(run_path / "resource_metrics.csv", row, fields)


def main() -> None:
    """Lấy mẫu định kỳ trong số giây cấu hình, dừng khi hết cửa sổ đo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-path", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("containers", nargs="*", help="Tên container đang chạy; bỏ trống để lấy tất cả")
    args = parser.parse_args()
    if args.seconds <= 0 or args.interval <= 0:
        raise ValueError("seconds and interval must be positive")
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        sample(args.run_path, args.containers)
        time.sleep(min(args.interval, max(0, deadline - time.monotonic())))


if __name__ == "__main__":
    main()
