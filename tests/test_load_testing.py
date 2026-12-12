"""Kiểm thử runner EXP02-A và phép tổng hợp campaign, không cần chạy Docker."""

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments import load_testing as exp02a


def test_cli_validates_manual_slot_and_campaign_isolation(tmp_path: Path) -> None:
    """CLI yêu cầu đủ rate/repetition và campaign không thể thoát khỏi output root."""
    args = exp02a.parse_arguments(["run", "--campaign", "trial_a", "--rate", "50", "--repetition", "2"])
    assert (args.rate, args.repetition) == (50, 2)
    with pytest.raises(SystemExit):
        exp02a.parse_arguments(["run", "--campaign", "trial_a", "--rate", "50"])
    with pytest.raises(ValueError):
        exp02a.campaign_dir(tmp_path, "../outside")
    assert exp02a.campaign_dir(tmp_path, "trial_a") != exp02a.campaign_dir(tmp_path, "trial_b")


def test_profile_rejects_invalid_rate_and_changed_partition(tmp_path: Path) -> None:
    """Rate phải dương và profile phải giữ input P1 của protocol."""
    config = tmp_path / "configs"
    config.mkdir()
    (config / "experiments.yaml").write_text(
        "load_testing:\n  kafka_input_partitions: 1\n  pilot_measurement_seconds: 60\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid rate"):
        exp02a.profile_for(tmp_path, 0, pilot=True)
    data = (config / "experiments.yaml").read_text(encoding="utf-8").replace(
        "kafka_input_partitions: 1", "kafka_input_partitions: 4"
    )
    (config / "experiments.yaml").write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid rate"):
        exp02a.profile_for(tmp_path, 100, pilot=False)


def test_build_workload_forwards_frozen_seed_and_expected_count(tmp_path: Path, monkeypatch) -> None:
    """Workload size và seed được suy ra từ offered rate và frozen profile."""
    captured = {}
    target = tmp_path / "workload.jsonl"

    def fake_prepare(root, count, seed, output, allow_replay=False):
        captured.update(count=count, seed=seed, output=output, allow_replay=allow_replay)
        return target, {"message_count": count, "sha256": "digest"}

    monkeypatch.setattr(exp02a, "prepare_workload", fake_prepare)
    path, info = exp02a.build_workload(
        tmp_path, tmp_path / "official", 50,
        {"warmup_seconds": 30, "measurement_seconds": 120, "seed": 42},
    )
    assert path == target and info["message_count"] == 7500
    assert captured == {"count": 7500, "seed": 42, "output": tmp_path / "official", "allow_replay": True}


def test_analyze_uses_completed_repetitions_and_keeps_incomplete(tmp_path: Path) -> None:
    """Summary chỉ dùng completed rows, còn metadata giữ incomplete status."""
    metrics = ["producer_msg_s", "spark_msg_s", "database_msg_s", "attainment", "mean_batch_size",
               "spark_batch_mean_ms", "spark_batch_p95_ms", "spark_batch_p99_ms", "application_batch_mean_ms",
               "e2e_mean_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "input_lag_peak",
               "output_lag_peak", "spark_cpu_mean", "spark_cpu_peak", "spark_ram_peak_mib", "drain_seconds",
               "persisted", "missing", "duplicates", "e2e_samples"]
    rows = []
    for repetition, status, throughput in ((1, "completed", 10.0), (2, "completed", 12.0), (3, "incomplete", 1000.0)):
        row = {metric: 1.0 for metric in metrics}
        row.update(campaign="trial_a", kind="official", rate=10, repetition=repetition,
                   run_id=f"run_{repetition}", status=status, spark_msg_s=throughput)
        rows.append(row)
    output = tmp_path / "trial_a"
    output.mkdir()
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    (output / "benchmark_metadata.json").write_text(
        json.dumps({"official_rates": [10]}), encoding="utf-8"
    )

    exp02a.analyze(output)

    summary = pd.read_csv(output / "load_summary.csv").iloc[0]
    assert summary.spark_msg_s_mean == 11.0
    assert summary.spark_msg_s_std == pytest.approx(2**0.5)
    metadata = json.loads((output / "benchmark_metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "incomplete"
    assert metadata["successful_runs"] == 2 and metadata["incomplete_runs"] == 1
