"""Kiểm tra tham số CLI benchmark mà không khởi chạy dịch vụ ngoài."""

import json

import pytest

from experiments import model_streaming_benchmark as benchmark
from experiments.model_streaming_benchmark import parse_arguments


def test_manual_run_requires_model_and_block() -> None:
    """Manual run chỉ hợp lệ khi có model và block cụ thể."""
    with pytest.raises(SystemExit):
        parse_arguments(["run"])
    with pytest.raises(SystemExit):
        parse_arguments(["run", "--model", "lr"])
    with pytest.raises(SystemExit):
        parse_arguments(["run", "--model", "lr", "--block", "4"])


def test_manual_run_accepts_valid_model_and_block() -> None:
    """CLI trả lại đúng model và block đã chọn."""
    args = parse_arguments(["run", "--model", "rf", "--block", "2"])
    assert (args.phase, args.model, args.block) == ("run", "rf", 2)


def test_campaign_pilot_and_aggregate_arguments() -> None:
    """Pilot một model và tổng hợp đều chọn đúng campaign riêng."""
    pilot = parse_arguments(["pilot", "--model", "lr", "--campaign", "exp03_new"])
    aggregate = parse_arguments(["aggregate", "--campaign", "exp03_new"])
    assert (pilot.model, pilot.campaign) == ("lr", "exp03_new")
    assert (aggregate.phase, aggregate.campaign) == ("aggregate", "exp03_new")
    with pytest.raises(SystemExit):
        parse_arguments(["aggregate", "--model", "lr"])
    with pytest.raises(SystemExit):
        parse_arguments(["pilot", "--block", "1"])


def test_aggregate_uses_selected_campaign(tmp_path, monkeypatch) -> None:
    """Lệnh aggregate chọn thư mục campaign và không khởi động Docker."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "models/deployment").mkdir(parents=True)
    (tmp_path / "configs/experiments.yaml").write_text("model_streaming_benchmark: {}\n", encoding="utf-8")
    (tmp_path / "models/deployment/manifest.json").write_text(json.dumps({"models": {}}), encoding="utf-8")
    output = tmp_path / "output/experiments/campaigns/new_campaign"
    output.mkdir(parents=True)
    (output / "comparison.csv").write_text("model,block,run_id,status\n", encoding="utf-8")
    called = []
    monkeypatch.setattr(benchmark, "aggregate_official", lambda root, selected: called.append(selected))
    benchmark.run_phase(tmp_path, "aggregate", campaign="new_campaign")
    assert called == [output]
