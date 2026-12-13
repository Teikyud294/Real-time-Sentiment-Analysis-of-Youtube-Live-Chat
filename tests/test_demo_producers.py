"""Unit tests cho LiveChatMessage, online_producer và replay_producer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ingestion import online_producer, replay_producer
from src.schemas import schema as schema_mod


def test_live_chat_message_backward_compat_and_microseconds(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed_dt = datetime(2026, 12, 13, 10, 0, 0, 0, tzinfo=timezone.utc)

    class _FakeDatetime:
        @staticmethod
        def now(tz=None):
            return fixed_dt

    monkeypatch.setattr(schema_mod, "datetime", _FakeDatetime)

    item = SimpleNamespace(
        id="msg-1",
        datetime="2026-12-13 17:00:00",
        message="Hay quá :thumbs_up:",
        author=SimpleNamespace(name="Viewer1"),
    )

    legacy = schema_mod.LiveChatMessage.format_Message(item, "vid123")
    assert legacy["collected_at"] == "2026-12-13T10:00:00.000000+00:00"
    assert "domain" not in legacy

    enriched = schema_mod.LiveChatMessage.format_Message(
        item,
        "vid123",
        domain="esports",
        run_id="live-1",
        produced_at="2026-12-13T10:00:00.000000+00:00",
    )
    assert enriched["domain"] == "esports"
    assert enriched["run_id"] == "live-1"
    assert enriched["produced_at"] == "2026-12-13T10:00:00.000000+00:00"


def test_domain_normalization() -> None:
    assert online_producer.normalize_domain("esport") == "esports"
    assert online_producer.normalize_domain("SPORTS") == "football"
    assert replay_producer.normalize_domain("music") == "music"
    with pytest.raises(ValueError):
        online_producer.normalize_domain("news")


def test_replay_producer_load_csv_jsonl_and_payload(tmp_path: Path) -> None:
    # 1. Đọc từ tập test thật của repo
    real_test_csv = Path("data/splits/in-domain/test.csv")
    if real_test_csv.is_file():
        csv_items = replay_producer.load_messages(real_test_csv, limit=5)
        assert len(csv_items) == 5
        for idx, item in enumerate(csv_items):
            payload = replay_producer.build_kafka_payload(item, run_id="demo-test", index=idx)
            assert payload["domain"] in ("esports", "football", "music")
            assert payload["message"]
            assert payload["video_id"]
            assert payload["run_id"] == "demo-test"
            for ts_field in ("timestamp", "collected_at", "produced_at"):
                parsed = datetime.fromisoformat(payload[ts_field])
                assert parsed.tzinfo is not None

    # 2. Đọc từ JSONL thiếu domain -> fallback sang default_domain
    jsonl_path = tmp_path / "sample.jsonl"
    jsonl_path.write_text(
        json.dumps({"message_id": "m1", "video_id": "v1", "message": "Cố lên"}) + "\n"
        + json.dumps({"message_id": "m2", "video_id": "v2", "domain": "football", "message": "Vào rồi"}) + "\n",
        encoding="utf-8",
    )
    all_items = replay_producer.load_messages(jsonl_path, default_domain="esport")
    assert [it["domain"] for it in all_items] == ["esports", "football"]

    only_football = replay_producer.load_messages(jsonl_path, default_domain="esports", domain_filter="sports")
    assert len(only_football) == 1
    assert only_football[0]["message"] == "Vào rồi"
