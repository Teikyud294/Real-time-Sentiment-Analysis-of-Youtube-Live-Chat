"""Kiểm thử EXP06 không cần chạy Docker hoặc Spark."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from experiments import partition_scalability as exp06
from experiments import model_streaming_benchmark as benchmark
from experiments.common.replay_producer import replay


def test_cli_validates_partitions_and_manual_run() -> None:
    """CLI chỉ nhận partition trong protocol và đủ tham số manual run."""
    assert exp06.parse_arguments(["pilot", "--rate", "100", "--campaign", "exp06_test"]).rate == 100
    with pytest.raises(SystemExit):
        exp06.parse_arguments(["run", "--partitions", "3", "--repetition", "1",
                               "--campaign", "exp06_test"])
    with pytest.raises(SystemExit):
        exp06.parse_arguments(["run", "--partitions", "4", "--campaign", "exp06_test"])
    with pytest.raises(ValueError):
        exp06.campaign_dir(Path("."), "../unsafe")


def test_campaign_paths_are_isolated(tmp_path) -> None:
    """Hai campaign hợp lệ luôn lưu bảng và workload ở hai thư mục riêng."""
    first = exp06.campaign_dir(tmp_path, "exp06_first")
    second = exp06.campaign_dir(tmp_path, "exp06_second")
    assert first != second
    assert first.parent == second.parent


def test_workload_replay_is_deterministic_and_explicit(tmp_path, monkeypatch) -> None:
    """Lặp nguồn theo chu kỳ nhưng mỗi instance có workload_index riêng."""
    sources = {}
    for domain in ("esports", "football", "music"):
        path = tmp_path / f"{domain}.jsonl"
        path.write_text("".join(json.dumps({"message_id": f"{domain}-{i}", "message": f"text {i}"}) + "\n"
                                for i in range(2)), encoding="utf-8")
        sources[domain] = path.name
    monkeypatch.setattr(benchmark, "DOMAINS", sources)
    first, meta = benchmark.prepare_workload(tmp_path, 12, 42, tmp_path / "first", allow_replay=True)
    second, _ = benchmark.prepare_workload(tmp_path, 12, 42, tmp_path / "second", allow_replay=True)
    assert first.read_bytes() == second.read_bytes()
    rows = [json.loads(line) for line in first.read_text("utf-8").splitlines()]
    assert len({row["workload_index"] for row in rows}) == 12
    assert meta["unique_raw_messages"] == 6 and meta["replayed_instances"] == 6
    with pytest.raises(ValueError):
        benchmark.prepare_workload(tmp_path, 15, 42, tmp_path / "first", allow_replay=True)


def test_workload_partition_key_is_stable_across_run_ids(tmp_path) -> None:
    """Cùng workload_index cho cùng key, message IDs vẫn tách theo run."""
    class Future:
        """Giả lập Kafka acknowledgement cho kiểm thử partition key."""

        def get(self, timeout):
            """Trả offset của partition giả lập."""
            return type("Ack", (), {"partition": 0, "offset": 0})()

    class Producer:
        """Ghi nhận key mà producer gửi tới Kafka."""

        def __init__(self):
            """Khởi tạo danh sách key đã gửi."""
            self.keys = []

        def send(self, topic, key, value):
            """Lưu key và trả acknowledgement giả lập."""
            self.keys.append(key)
            return Future()

    keys = []
    for name in ("run-a", "run-b"):
        run = tmp_path / name
        run.mkdir()
        producer = Producer()
        replay([{"workload_index": 0, "message_id": "workload-0", "domain": "esports",
                 "message": "first"},
                {"workload_index": 1, "message_id": "workload-1", "domain": "music",
                 "message": "second"}], "topic", "unused", 10000, run, producer=producer)
        keys.append(producer.keys)
    assert keys[0] == keys[1]
    assert keys[0][0] != keys[0][1]


def test_partition_distribution_includes_empty_partition(tmp_path) -> None:
    """Tổng partition count phải tính cả partition không nhận message."""
    run = tmp_path / "output/experiments/run-a"
    run.mkdir(parents=True)
    path = run / "producer_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["status", "partition"])
        writer.writeheader()
        writer.writerows([{"status": "acknowledged", "partition": "0"},
                          {"status": "acknowledged", "partition": "0"},
                          {"status": "acknowledged", "partition": "1"}])
    outcome = {"run_id": "run-a", "status": "completed", "summary": {"producer_acknowledged": 3}}
    profile = {"kafka_partitions": 4, "target_rate_messages_per_second": 30,
               "measurement_seconds": 60}
    row = exp06.run_row(tmp_path, outcome, profile, "pilot", "exp06_test", 1)
    assert json.loads(row["partition_counts_json"]) == [2, 1, 0, 0]
    assert row["partition_min"] == 0 and row["partition_max"] == 2


def test_freeze_requires_confirmed_model(tmp_path, monkeypatch) -> None:
    """Chặn freeze khi lựa chọn model vẫn là pending_confirmation."""
    monkeypatch.setattr(exp06, "baseline", lambda root: {
        "model": "lr", "confirmed_model": None, "confirmation_status": "pending_confirmation"})
    args = exp06.parse_arguments(["freeze", "--rate", "100", "--campaign", "exp06_test"])
    with pytest.raises(RuntimeError, match="confirmation"):
        exp06.execute(tmp_path, args)


def test_freeze_rejects_legacy_partition_keys(tmp_path, monkeypatch) -> None:
    """Pilot cũ dùng message ID theo run không thể làm mốc official."""
    monkeypatch.setattr(exp06, "baseline", lambda root: {
        "model": "lr", "confirmed_model": "lr", "confirmation_status": "confirmed"})
    output = exp06.campaign_dir(tmp_path, "exp06_test")
    output.mkdir(parents=True)
    (output / "pilot.csv").write_text(
        "status,rate,partitions,run_id\ncompleted,100,4,legacy-run\n", encoding="utf-8")
    run = tmp_path / "output/experiments/legacy-run"
    run.mkdir(parents=True)
    (run / "metadata.json").write_text("{}", encoding="utf-8")
    args = exp06.parse_arguments(["freeze", "--rate", "100", "--campaign", "exp06_test"])
    with pytest.raises(RuntimeError, match="stable workload_index"):
        exp06.execute(tmp_path, args)
    assert not (output / "frozen_configuration.json").exists()


def test_freeze_records_reproducible_official_schedule(tmp_path, monkeypatch) -> None:
    """Freeze giữ checksum workload và thứ tự 12 slot theo seed 42."""
    status = {"model": "lr", "confirmed_model": "lr", "confirmation_status": "confirmed"}
    monkeypatch.setattr(exp06, "baseline", lambda root: status)
    profile = {"seed": 42, "partition_counts": [1, 2, 4, 8], "repetitions": 3,
               "warmup_seconds": 30, "measurement_seconds": 120,
               "target_rate_messages_per_second": 100}
    monkeypatch.setattr(exp06, "profile_for", lambda root, rate, partitions, pilot: profile)
    output = exp06.campaign_dir(tmp_path, "exp06_test")
    output.mkdir(parents=True)
    (output / "pilot.csv").write_text(
        "status,rate,partitions,run_id\ncompleted,100,4,pilot-run\n", encoding="utf-8")
    run = tmp_path / "output/experiments/pilot-run"
    run.mkdir(parents=True)
    (run / "metadata.json").write_text(
        json.dumps({"partition_key_strategy": "workload_index_v1"}), encoding="utf-8")
    workload = output / "official_workload/raw_workload.jsonl"
    workload.parent.mkdir()
    workload.write_text('{"message": "example"}\n', encoding="utf-8")
    digest = hashlib.sha256(workload.read_bytes()).hexdigest()
    monkeypatch.setattr(exp06, "prepare_workload", lambda *args, **kwargs:
                        (workload, {"sha256": digest, "message_count": 15000}))
    args = exp06.parse_arguments(["freeze", "--rate", "100", "--campaign", "exp06_test"])
    exp06.execute(tmp_path, args)
    frozen = json.loads((output / "frozen_configuration.json").read_text(encoding="utf-8"))
    assert frozen["workload"]["sha256"] == digest
    assert [(item["repetition"], item["partitions"]) for item in frozen["run_schedule"]] == [
        (1, 4), (1, 2), (1, 8), (1, 1),
        (2, 8), (2, 4), (2, 1), (2, 2),
        (3, 2), (3, 8), (3, 4), (3, 1),
    ]
    exp06.execute(tmp_path, args)


def test_analyze_keeps_incomplete_and_calculates_speedup(tmp_path) -> None:
    """Speedup tính theo Spark throughput đã đo; run lỗi vẫn ở comparison."""
    output = tmp_path / "campaign"
    output.mkdir()
    rows = []
    for partitions, throughput in ((1, 10), (2, 15)):
        for repetition in (1, 2, 3):
            rows.append({"partitions": partitions, "repetition": repetition,
                         "run_id": f"p{partitions}-r{repetition}", "status": "completed",
                         "spark_msg_s": throughput, "e2e_p95_ms": 100 / partitions})
    rows.append({"partitions": 4, "repetition": 1, "run_id": "failed", "status": "failed"})
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    exp06.analyze(tmp_path, output)
    summary = pd.read_csv(output / "partition_summary.csv").set_index("partitions")
    assert summary.loc[2, "throughput_speedup"] == 1.5
    assert summary.loc[2, "partition_normalized_speedup"] == .75
    assert summary.loc[2, "e2e_p95_reduction_pct"] == 50
    metadata = json.loads((output / "benchmark_metadata.json").read_text("utf-8"))
    assert metadata["status"] == "incomplete" and metadata["official_runs"] == 7
