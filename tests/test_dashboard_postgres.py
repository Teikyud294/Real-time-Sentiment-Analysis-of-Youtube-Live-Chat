"""Unit & Streamlit AppTest cho Dashboard PostgreSQL (src/dashboard/db.py & app.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.dashboard import db


def _sample_predictions_df() -> pd.DataFrame:
    base = datetime(2026, 12, 13, 3, 30, 0, tzinfo=timezone.utc)
    rows = [
        {
            "id": 1,
            "message_id": "demo-000001",
            "video_id": "vid-esports",
            "domain": "esports",
            "message": "1S cố lên 🔥",
            "clean_message": "One Star Esports cố lên 🔥",
            "sentiment": "positive",
            "confidence": 0.92,
            "model_name": "lr",
            "model_version": "ml09_final_lr_candidate",
            "run_id": "demo-run-1",
            "collected_at": base,
            "produced_at": base,
            "kafka_timestamp": base + timedelta(milliseconds=15),
            "processed_at": base + timedelta(milliseconds=120),
            "db_written_at": base + timedelta(milliseconds=165),
            "kafka_to_spark_ms": 105.0,
            "spark_to_db_ms": 45.0,
            "e2e_latency_ms": 165.0,
        },
        {
            "id": 2,
            "message_id": "demo-000002",
            "video_id": "vid-football",
            "domain": "football",
            "message": "Đá chán quá",
            "clean_message": "Đá chán quá",
            "sentiment": "negative",
            "confidence": 0.88,
            "model_name": "lr",
            "model_version": "ml09_final_lr_candidate",
            "run_id": "demo-run-1",
            "collected_at": base + timedelta(seconds=10),
            "produced_at": base + timedelta(seconds=10),
            "kafka_timestamp": base + timedelta(seconds=10, milliseconds=20),
            "processed_at": base + timedelta(seconds=10, milliseconds=150),
            "db_written_at": base + timedelta(seconds=10, milliseconds=210),
            "kafka_to_spark_ms": 130.0,
            "spark_to_db_ms": 60.0,
            "e2e_latency_ms": 210.0,
        },
        {
            "id": 3,
            "message_id": "demo-000003",
            "video_id": "vid-music",
            "domain": "music",
            "message": "Mấy giờ hát vậy",
            "clean_message": "Mấy giờ hát vậy",
            "sentiment": "neutral",
            "confidence": 0.79,
            "model_name": "lr",
            "model_version": "ml09_final_lr_candidate",
            "run_id": "demo-run-2",
            "collected_at": base + timedelta(seconds=40),
            "produced_at": base + timedelta(seconds=40),
            "kafka_timestamp": base + timedelta(seconds=40, milliseconds=10),
            "processed_at": base + timedelta(seconds=40, milliseconds=90),
            "db_written_at": base + timedelta(seconds=40, milliseconds=130),
            "kafka_to_spark_ms": 80.0,
            "spark_to_db_ms": 40.0,
            "e2e_latency_ms": 130.0,
        },
    ]
    return pd.DataFrame(rows)


def test_postgres_config_from_env(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "POSTGRES_HOST=127.0.0.1\n"
        "POSTGRES_PORT=5544\n"
        "POSTGRES_DB=custom_db\n"
        "POSTGRES_USER=reader\n"
        "POSTGRES_PASSWORD=secret\n"
        "POSTGRES_SCHEMA=analytics\n"
        "DASHBOARD_REFRESH_SECONDS=8\n",
        encoding="utf-8",
    )
    cfg = db.PostgresConfig.from_env(env_file)
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 5544
    assert cfg.dbname == "custom_db"
    assert cfg.user == "reader"
    assert cfg.password == "secret"
    assert cfg.schema == "analytics"
    assert cfg.refresh_seconds == 8


def test_resolve_connect_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db.sys, "platform", "win32")
    assert db._resolve_connect_host("localhost") == "127.0.0.1"
    assert db._resolve_connect_host("LOCALHOST") == "127.0.0.1"
    assert db._resolve_connect_host("postgres") == "postgres"
    assert db._resolve_connect_host("10.0.0.5") == "10.0.0.5"

    monkeypatch.setattr(db.sys, "platform", "linux")
    assert db._resolve_connect_host("localhost") == "localhost"


def test_analytics_helpers_and_nat_edge_cases() -> None:
    df = _sample_predictions_df()

    breakdown = db.compute_sentiment_breakdown(df)
    assert breakdown["total"] == 3
    assert breakdown["positive"] == 1
    assert breakdown["negative"] == 1
    assert breakdown["neutral"] == 1
    assert breakdown["avg_e2e_ms"] == pytest.approx(168.3, abs=0.2)

    ts = db.build_sentiment_timeseries(df, freq="30s")
    assert int(ts["total"].sum()) == 3
    assert set(["time_bucket", "positive", "negative", "neutral", "total", "net_sentiment"]).issubset(ts.columns)

    mon_ts = db.build_monitoring_timeseries(df, freq="30s")
    assert int(mon_ts["messages"].sum()) == 3
    assert (mon_ts["throughput_msg_s"] > 0).all()

    summary = db.summarize_monitoring(df, bucket_freq="30s")
    assert summary["total_messages"] == 3
    assert summary["active_runs"] == 2
    assert summary["mean_e2e_ms"] is not None
    assert summary["p95_e2e_ms"] is not None

    runs_tbl = db.build_run_summary_table(df)
    assert len(runs_tbl) == 2
    assert set(runs_tbl["run_id"]) == {"demo-run-1", "demo-run-2"}

    # Kiểm tra an toàn với DataFrame rỗng và toàn bộ timestamp NaT
    empty_df = pd.DataFrame(columns=db.PREDICTION_COLUMNS)
    assert db.compute_sentiment_breakdown(empty_df)["total"] == 0
    assert db.build_sentiment_timeseries(empty_df).empty
    assert db.build_monitoring_timeseries(empty_df).empty
    assert db.summarize_monitoring(empty_df)["total_messages"] == 0
    assert db.build_run_summary_table(empty_df).empty

    nat_df = df.copy()
    for col_name in db.TIMESTAMP_COLUMNS:
        nat_df[col_name] = pd.NaT
    assert db.build_sentiment_timeseries(nat_df).empty
    assert db.build_monitoring_timeseries(nat_df).empty


def test_dashboard_apptest_states(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    sample_df = _sample_predictions_df()
    options = {
        "run_ids": ["demo-run-1", "demo-run-2"],
        "domains": ["esports", "football", "music"],
        "video_ids": ["vid-esports", "vid-football", "vid-music"],
        "model_names": ["lr"],
        "table_ready": True,
        "error": None,
    }

    # (a) Có dữ liệu
    monkeypatch.setattr(db, "check_connection", lambda cfg: (True, "Kết nối OK (3 bản ghi)"))
    monkeypatch.setattr(db, "fetch_filter_options", lambda cfg: options)
    monkeypatch.setattr(db, "fetch_predictions", lambda cfg, **kwargs: sample_df)

    at_ok = AppTest.from_file("src/dashboard/app.py", default_timeout=20)
    at_ok.run()
    assert not at_ok.exception
    assert len(at_ok.warning) == 0
    assert len(at_ok.metric) >= 10

    # (b) Bảng rỗng
    monkeypatch.setattr(db, "fetch_predictions", lambda cfg, **kwargs: pd.DataFrame(columns=db.PREDICTION_COLUMNS))
    at_empty = AppTest.from_file("src/dashboard/app.py", default_timeout=20)
    at_empty.run()
    assert not at_empty.exception
    assert len(at_empty.warning) >= 1

    # (c) Mất kết nối DB
    monkeypatch.setattr(db, "check_connection", lambda cfg: (False, "Connection refused"))
    at_down = AppTest.from_file("src/dashboard/app.py", default_timeout=20)
    at_down.run()
    assert not at_down.exception
    assert len(at_down.error) >= 1

    # (d) Tất cả timestamp là NaT (không được crash khi format_latest_time)
    nat_df = sample_df.copy()
    for col_name in db.TIMESTAMP_COLUMNS:
        nat_df[col_name] = pd.NaT
    monkeypatch.setattr(db, "check_connection", lambda cfg: (True, "Kết nối OK"))
    monkeypatch.setattr(db, "fetch_predictions", lambda cfg, **kwargs: nat_df)
    at_nat = AppTest.from_file("src/dashboard/app.py", default_timeout=20)
    at_nat.run()
    assert not at_nat.exception
