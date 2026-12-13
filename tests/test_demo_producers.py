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


def test_online_producer_seektime_fast_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    created_calls: list[dict] = []
    sent_records: list[dict] = []
    used_modes: list[str] = []

    class _FakeFuture:
        def add_callback(self, fn):
            fn(None)

        def add_errback(self, fn):
            pass

    class _FakeProducer:
        def send(self, topic, key=None, value=None):
            sent_records.append({"topic": topic, "key": key, "value": value})
            return _FakeFuture()

        def flush(self):
            pass

        def close(self):
            pass

    class _FakeBatch:
        def __init__(self, items):
            self._items = items

        @property
        def items(self):
            used_modes.append("items")
            return self._items

        def sync_items(self):
            used_modes.append("sync_items")
            return self._items

    class _FakeChat:
        def __init__(self, items):
            self._items = items
            self._alive = True

        def is_alive(self):
            return self._alive

        def get(self):
            self._alive = False
            return _FakeBatch(self._items)

        def terminate(self):
            pass

    sample_items = [
        SimpleNamespace(
            id="yt-1",
            datetime="2026-11-01 19:00:00",
            message="1S cố lên",
            author=SimpleNamespace(name="UserA"),
        )
    ]

    def _fake_create(video_id: str, seektime: int = -1):
        created_calls.append({"video_id": video_id, "seektime": seektime})
        return _FakeChat(sample_items)

    monkeypatch.setattr(online_producer.pytchat, "create", _fake_create)
    monkeypatch.setattr(online_producer.time, "sleep", lambda _: None)

    with pytest.raises(ValueError):
        online_producer.handle_online_stream(
            _FakeProducer(),
            "aFQnJc-TyNo",
            "youtube-live-chat",
            seektime=-2,
        )

    online_producer.handle_online_stream(
        _FakeProducer(),
        "aFQnJc-TyNo",
        "youtube-live-chat",
        domain="esport",
        run_id="yt-sync",
        seektime=2100,
        fast=False,
    )
    assert created_calls[-1] == {"video_id": "aFQnJc-TyNo", "seektime": 2100}
    assert used_modes[-1] == "sync_items"
    assert sent_records[-1]["key"] == b"aFQnJc-TyNo"
    assert sent_records[-1]["value"]["domain"] == "esports"
    assert sent_records[-1]["value"]["run_id"] == "yt-sync"
    assert datetime.fromisoformat(sent_records[-1]["value"]["produced_at"]).tzinfo is not None

    online_producer.handle_online_stream(
        _FakeProducer(),
        "aFQnJc-TyNo",
        "youtube-live-chat",
        domain="esports",
        run_id="yt-fast",
        seektime=1500,
        fast=True,
    )
    assert created_calls[-1] == {"video_id": "aFQnJc-TyNo", "seektime": 1500}
    assert used_modes[-1] == "items"
