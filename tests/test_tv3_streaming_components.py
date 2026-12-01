"""Unit & integration tests cho các module độc lập của TV3 (Config, Sink, Metrics, Inference, Dashboard)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from configs.setting import (
    PARQUET_OUTPUT_COLUMNS,
    SENTIMENT_LABELS,
    Settings,
    normalize_domain,
)
from src.dashboard.app import build_sentiment_timeseries, compute_sentiment_breakdown
from src.dashboard.mock_data import append_mock_batch, generate_mock_dataset
from src.streaming.consumerMetrics import (
    ConsumerMetricsLogger,
    compute_latency_stats,
    read_metrics,
    summarize_metrics,
)
from src.streaming.inference_adapter import (
    JoblibSentimentPredictor,
    MockSentimentPredictor,
    build_predictor,
    predict_pandas_dataframe,
)
from src.streaming.sink import (
    get_pyarrow_schema,
    normalize_pandas_output,
    read_parquet_messages,
    write_pandas_parquet,
)


def test_settings_from_env_and_domain_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "\n".join([
            "KAFKA_BOOTSTRAP_SERVERS=kafka:29092",
            "TOPIC_NAME=ytb-chat",
            "STREAM_MODE=online",
            "TARGET_RATE=50",
            "CHAT_DOMAIN=esport",
            "OUTPUT_PARQUET_PATH=output/custom_parquet",
            "METRICS_DIR=output/custom_metrics",
            "SENTIMENT_MODEL_BACKEND=mock",
            "DASHBOARD_REFRESH_SECONDS=7",
        ]),
        encoding="utf-8",
    )
    settings = Settings.from_env(env_file=env_file)
    assert settings.kafka_bootstrap_servers == "kafka:29092"
    assert settings.kafka_topic == "ytb-chat"
    assert settings.chat_domain == "esports"
    assert settings.dashboard_refresh_seconds == 7

    replay_settings = Settings(topic_name="ytb-chat", stream_mode="replay", target_rate=100)
    assert replay_settings.kafka_topic == "ytb-chat-benchmark-100msg-s"

    assert normalize_domain("ESPORT") == "esports"
    assert normalize_domain("sports") == "football"
    with pytest.raises(ValueError):
        normalize_domain("unknown-domain")

    bad_joblib = Settings(sentiment_model_backend="joblib", sentiment_model_path=tmp_path / "missing.joblib")
    with pytest.raises(FileNotFoundError):
        bad_joblib.validate_streaming()


def test_mock_predictor_and_edge_cases() -> None:
    predictor = MockSentimentPredictor()
    preds = predictor.predict_batch([
        "One Star Esports cố lên vô địch 🔥",
        "Đánh dở quá, lag tệ thật sự 😭",
        "Trận này mấy giờ bắt đầu vậy",
        "",
        None,
        float("nan"),
    ])
    assert [lbl for lbl, _ in preds] == [
        "positive",
        "negative",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
    ]
    assert all(0.0 <= score <= 1.0 for _, score in preds)
    assert predictor.predict_batch([]) == []


def test_joblib_predictor_contract_and_empty_inputs(tmp_path: Path) -> None:
    texts = [
        "quá hay xuất sắc tuyệt vời",
        "cố lên vô địch đỉnh cao",
        "tệ quá chán dở lag",
        "thua rồi thất vọng ghét",
        "mấy giờ bắt đầu trận đấu",
        "tỷ số hiện tại là bao nhiêu",
    ]
    labels = [0, 0, 1, 1, 2, 2]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(texts, labels)

    run_dir = tmp_path / "run_lr"
    run_dir.mkdir()
    joblib.dump(pipe, run_dir / "model.joblib")

    predictor = build_predictor(backend="joblib", model_path=run_dir)
    assert isinstance(predictor, JoblibSentimentPredictor)
    assert predictor.predict_batch([]) == []

    preds = predictor.predict_batch(["quá hay tuyệt vời", "tệ quá chán", None, ""])
    assert len(preds) == 4
    assert preds[0][0] == "positive"
    assert preds[1][0] == "negative"
    assert all(lbl in SENTIMENT_LABELS and 0.0 <= score <= 1.0 for lbl, score in preds)

    df = pd.DataFrame({"message_id": ["1", "2"], "clean_message": ["cố lên vô địch", "thất vọng tệ quá"]})
    out = predict_pandas_dataframe(df, predictor=predictor)
    assert list(out["sentiment_label"]) == ["positive", "negative"]
    assert (out["model_name"] == predictor.model_name).all()


def test_parquet_sink_hive_roundtrip_and_resilience(tmp_path: Path) -> None:
    now = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
    raw = pd.DataFrame([
        {
            "message_id": "m1",
            "video_id": "vid_esports",
            "author": "Alice",
            "message": "1S cố lên 🔥",
            "clean_message": "One Star Esports cố lên 🔥",
            "sentiment_label": "positive",
            "sentiment_score": 0.91,
            "timestamp": now - timedelta(seconds=5),
            "collected_at": now - timedelta(seconds=5),
            "kafka_timestamp": now - timedelta(seconds=4.8),
            "processed_at": now - timedelta(seconds=4.5),
        },
        {
            "message_id": "m2",
            "video_id": "vid_football",
            "author": "Bob",
            "message": "Lag quá tệ 😭",
            "clean_message": "Lag quá tệ 😭",
            "sentiment_label": "negative",
            "sentiment_score": 0.88,
            "timestamp": now - timedelta(seconds=2),
            "collected_at": now - timedelta(seconds=2),
            "kafka_timestamp": now - timedelta(seconds=1.9),
            "processed_at": now - timedelta(seconds=1.7),
        },
    ])

    parquet_dir = tmp_path / "parquet"
    written = write_pandas_parquet(raw, parquet_dir, batch_id=1, processed_at=now)
    assert len(written) == 2
    assert all(p.suffix == ".parquet" and p.exists() for p in written)

    # Tạo file tạm / staging / corrupt giống khi Spark đang ghi đồng thời
    temp_dir = parquet_dir / "_temporary" / "0"
    temp_dir.mkdir(parents=True)
    (temp_dir / "part-in-flight.parquet").write_bytes(b"not-a-parquet")
    (parquet_dir / "event_date=2026-12-01" / "video_id=vid_esports" / "partial.parquet.tmp").write_bytes(b"tmp")
    (parquet_dir / "event_date=2026-12-01" / "video_id=vid_esports" / "corrupt.parquet").write_bytes(b"bad")

    loaded = read_parquet_messages(parquet_dir)
    assert list(loaded.columns) == list(PARQUET_OUTPUT_COLUMNS)
    assert len(loaded) == 2
    assert set(loaded["video_id"]) == {"vid_esports", "vid_football"}
    assert set(loaded["event_date"]) == {"2026-12-01"}
    assert loaded.loc[loaded["message_id"] == "m1", "e2e_latency_ms"].iloc[0] == pytest.approx(500.0, abs=1.0)
    assert loaded.loc[loaded["message_id"] == "m1", "kafka_latency_ms"].iloc[0] == pytest.approx(300.0, abs=1.0)

    only_pos = read_parquet_messages(parquet_dir, video_id="vid_esports", sentiment_labels=["positive"])
    assert len(only_pos) == 1
    assert only_pos.iloc[0]["message_id"] == "m1"

    assert len(get_pyarrow_schema()) == len(PARQUET_OUTPUT_COLUMNS)
    assert normalize_pandas_output(pd.DataFrame()).empty
    assert read_parquet_messages(tmp_path / "nonexistent").empty


def test_consumer_metrics_logger_and_summary(tmp_path: Path) -> None:
    assert compute_latency_stats([]) == (None, None, None)
    assert compute_latency_stats([None, np.nan, -10.0]) == (None, None, None)
    mean, p95, p99 = compute_latency_stats([100.0, 200.0, 300.0, 400.0, 500.0])
    assert mean == pytest.approx(300.0)
    assert p95 >= 480.0
    assert p99 >= p95

    metrics_dir = tmp_path / "metrics"
    logger = ConsumerMetricsLogger(metrics_dir, run_id="exp 100/msg", mode="replay", target_rate=100)
    logger.record_batch(
        batch_id=0,
        total_count=50,
        valid_count=48,
        elapsed_seconds=0.5,
        kafka_latencies_ms=[40.0, 60.0, 80.0],
        e2e_latencies_ms=[150.0, 250.0, 350.0],
    )
    logger.record_batch(
        batch_id=1,
        total_count=100,
        valid_count=100,
        elapsed_seconds=0.8,
        kafka_latencies_ms=[50.0, 70.0],
        e2e_latencies_ms=[200.0, 400.0],
    )

    df = read_metrics(metrics_dir)
    assert len(df) == 2
    assert list(df["batch_id"]) == [0, 1]
    assert list(df["invalid_count"]) == [2, 0]

    summary = summarize_metrics(df)
    assert summary["batches"] == 2
    assert summary["total_messages"] == 150
    assert summary["valid_messages"] == 148
    assert summary["invalid_messages"] == 2
    assert summary["peak_throughput_msg_s"] == pytest.approx(125.0)
    assert summary["mean_e2e_latency_ms"] is not None


def test_mock_data_and_dashboard_helpers_and_streamlit_apptest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parquet_dir = tmp_path / "parquet"
    metrics_dir = tmp_path / "metrics"

    res = generate_mock_dataset(
        parquet_dir,
        metrics_dir,
        num_batches=6,
        messages_per_batch=15,
        span_minutes=10,
        run_id="test-run",
        reset=True,
        seed=7,
    )
    assert res["batches"] == 6
    assert res["messages"] > 0

    appended = append_mock_batch(parquet_dir, metrics_dir, batch_size=10, run_id="test-run")
    assert appended["batch_id"] == 6

    df = read_parquet_messages(parquet_dir)
    assert len(df) == res["messages"] + 10

    breakdown = compute_sentiment_breakdown(df)
    assert breakdown["total"] == len(df)
    assert breakdown["positive"] + breakdown["neutral"] + breakdown["negative"] == len(df)

    ts = build_sentiment_timeseries(df, freq="1min")
    assert not ts.empty
    assert int(ts["total"].sum()) == len(df)

    # Smoke test Streamlit Dashboard MVP trực tiếp bằng AppTest (không cần mở browser)
    monkeypatch.setenv("OUTPUT_PARQUET_PATH", str(parquet_dir))
    monkeypatch.setenv("METRICS_DIR", str(metrics_dir))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("src/dashboard/app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 5

    # Test trạng thái rỗng khi chưa có dữ liệu
    monkeypatch.setenv("OUTPUT_PARQUET_PATH", str(tmp_path / "empty_parquet"))
    monkeypatch.setenv("METRICS_DIR", str(tmp_path / "empty_metrics"))
    at_empty = AppTest.from_file("src/dashboard/app.py", default_timeout=20)
    at_empty.run()
    assert not at_empty.exception
    assert len(at_empty.info) >= 1


def test_pyspark_pandas_udf_metrics_and_parquet_interop(tmp_path: Path) -> None:
    import os
    import sys

    from pyspark.sql import SparkSession
    from src.streaming.inference_adapter import predict_spark_dataframe
    from src.streaming.sink import prepare_spark_output

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder.appName("TV3-Pytest")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        now = datetime.now(timezone.utc)
        rows = [
            (
                "m1",
                "vid_esports",
                "Alice",
                "1S cố lên 🔥",
                "One Star Esports cố lên 🔥",
                now - timedelta(seconds=2),
                now - timedelta(seconds=2),
                now - timedelta(seconds=1.5),
            ),
            (
                "m2",
                "vid_esports",
                "Bob",
                "Lag quá tệ 😭",
                "Lag quá tệ 😭",
                now - timedelta(seconds=1),
                now - timedelta(seconds=1),
                now - timedelta(seconds=0.8),
            ),
            ("m3", "vid_music", "Carol", "Mấy giờ rồi", "Mấy giờ rồi", now, now, now),
        ]
        df = spark.createDataFrame(
            rows,
            [
                "message_id",
                "video_id",
                "author",
                "message",
                "clean_message",
                "timestamp",
                "collected_at",
                "kafka_timestamp",
            ],
        )

        pred_df = predict_spark_dataframe(df, backend="mock", text_col="clean_message")
        out_df = prepare_spark_output(pred_df, batch_id=7, model_name="mock-lexicon").cache()
        assert out_df.columns == list(PARQUET_OUTPUT_COLUMNS)

        by_id = {r["message_id"]: r.asDict() for r in out_df.collect()}
        assert by_id["m1"]["sentiment_label"] == "positive"
        assert by_id["m2"]["sentiment_label"] == "negative"
        assert by_id["m3"]["sentiment_label"] == "neutral"
        assert by_id["m1"]["e2e_latency_ms"] >= 1500.0

        logger = ConsumerMetricsLogger(tmp_path / "metrics", run_id="spark-test")
        rec = logger.record_spark_batch(batch_id=7, total_count=4, valid_df=out_df, elapsed_seconds=0.25)
        assert rec.valid_count == 3
        assert rec.invalid_count == 1
        assert rec.e2e_latency_mean_ms is not None
        out_df.unpersist()

        # Kiểm chứng 2 chiều: Spark đọc chuẩn Parquet Hive-partitioned do write_pandas_parquet ghi ra
        parquet_dir = tmp_path / "parquet_interop"
        generate_mock_dataset(parquet_dir, tmp_path / "mock_metrics", num_batches=2, messages_per_batch=10, reset=True)
        spark_read = spark.read.parquet(str(parquet_dir))
        assert spark_read.count() > 0
        assert set(PARQUET_OUTPUT_COLUMNS).issubset(set(spark_read.columns))
    finally:
        spark.stop()

