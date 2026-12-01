"""Bộ sinh dữ liệu giả theo đúng schema Parquet + Metrics để kiểm thử Dashboard độc lập."""

from __future__ import annotations

import argparse
import random
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from configs.setting import load_settings
from src.streaming.consumerMetrics import ConsumerMetricsLogger, read_metrics
from src.streaming.inference_adapter import predict_pandas_dataframe
from src.streaming.sink import write_pandas_parquet

_VIDEO_POOLS: dict[str, list[tuple[str, str]]] = {
    "esports_aov_final": [
        ("One Star Esports cố lên 🍀🍀", "One Star Esports cố lên 🍀🍀"),
        ("Saigon Phantom đánh đỉnh quá anh em ơi 🔥", "Saigon Phantom đánh đỉnh quá anh em ơi 🔥"),
        ("BO5 căng thật sự, ván 7 xem cho đã!", "BO5 căng thật sự, ván 7 xem cho đã!"),
        ("Chúc mừng One Star Esports vô địch 🏆🎉", "Chúc mừng One Star Esports vô địch 🏆🎉"),
        ("Pha giao tranh vừa rồi xuất sắc quá :))", "Pha giao tranh vừa rồi xuất sắc quá :))"),
        ("Đánh gì chán quá, thua rồi 😭", "Đánh gì chán quá, thua rồi 😭"),
        ("Lag quá không xem nổi, tệ thật sự 😡", "Lag quá không xem nổi, tệ thật sự 😡"),
        ("Pha đó xử lý dở quá, tạch sớm thôi", "Pha đó xử lý dở quá, tạch sớm thôi"),
        ("Tỷ số hiện tại là 2-2 rồi mọi người", "Tỷ số hiện tại là 2-2 rồi mọi người"),
        ("Trận này đánh map nào vậy mọi người?", "Trận này đánh map nào vậy mọi người?"),
        ("Ai đang cầm rừng bên SGP thế", "Ai đang cầm rừng bên Saigon Phantom thế"),
        ("Mấy giờ bắt đầu ván tiếp theo", "Mấy giờ bắt đầu ván tiếp theo"),
    ],
    "football_vn_cup": [
        ("Việt Nam vô địch! Quá tuyệt vời 🔥❤️", "Việt Nam vô địch! Quá tuyệt vời 🔥❤️"),
        ("Ghi bàn đỉnh cao luôn, xuất sắc 👏👏", "Ghi bàn đỉnh cao luôn, xuất sắc 👏👏"),
        ("Cố lên đội tuyển Việt Nam ơi 🎉", "Cố lên đội tuyển Việt Nam ơi 🎉"),
        ("Trọng tài bắt chán quá, ức chế thật sự 😡", "Trọng tài bắt chán quá, ức chế thật sự 😡"),
        ("Đá dở quá, hàng thủ lỗi liên tục 😭", "Đá dở quá, hàng thủ lỗi liên tục 😭"),
        ("Câu giờ lâu quá, thất vọng ghê", "Câu giờ lâu quá, thất vọng ghê"),
        ("Tỷ số đang là 1-0 phút 65", "Tỷ số đang là 1-0 phút 65"),
        ("Hiệp 2 bù giờ mấy phút vậy", "Hiệp 2 bù giờ mấy phút vậy"),
        ("Đội hình ra sân hôm nay ai đá tiền đạo?", "Đội hình ra sân hôm nay ai đá tiền đạo?"),
    ],
    "music_exsh_live": [
        ("Giọng hát ngọt và hay quá, yêu quá đi 🥰💗", "Giọng hát ngọt và hay quá, yêu quá đi 🥰💗"),
        ("Sân khấu hôm nay đẹp quá, 10 điểm tuyệt vời 🔥", "Sân khấu hôm nay đẹp quá, 10 điểm tuyệt vời 🔥"),
        ("Hóng quá mọi người ơi, mãi đỉnh :))", "Hóng quá mọi người ơi, mãi đỉnh :))"),
        ("Âm thanh bị lag với lỗi quá, nghe chán ghê 😒", "Âm thanh bị lag với lỗi quá, nghe chán ghê 😒"),
        ("Chờ lâu quá rồi, tệ thật sự 😭", "Chờ lâu quá rồi, tệ thật sự 😭"),
        ("Tiết mục tiếp theo là bài gì vậy mọi người", "Tiết mục tiếp theo là bài gì vậy mọi người"),
        ("Bây giờ là 20:30 rồi", "Bây giờ là 20:30 rồi"),
        ("Cho hỏi tên ca khúc đang phát với ạ", "Cho hỏi tên ca khúc đang phát với ạ"),
    ],
}

_AUTHORS: tuple[str, ...] = (
    "MinhAnh_99",
    "TuanKiet_VN",
    "HoangNamGaming",
    "LanPhuong_Live",
    "DucHuy2026",
    "BaoTram_Fan",
    "QuocBao_Pro",
    "ThanhThao",
    "GiaHuy_Chat",
    "KhanhLinh",
    "HaiDang_07",
    "NgocDiep",
)


def _build_batch_frame(
    *,
    batch_id: int,
    batch_size: int,
    batch_end_time: datetime,
    rng: random.Random,
    video_ids: list[str],
    batch_window_seconds: float = 30.0,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _ in range(batch_size):
        vid = rng.choice(video_ids)
        raw_msg, clean_msg = rng.choice(_VIDEO_POOLS[vid])
        offset_s = rng.uniform(0.0, batch_window_seconds)
        event_ts = batch_end_time - timedelta(seconds=offset_s)

        kafka_delay_ms = rng.uniform(25.0, 180.0)
        spark_delay_ms = rng.uniform(90.0, 420.0)
        collected_ts = event_ts
        kafka_ts = collected_ts + timedelta(milliseconds=kafka_delay_ms)
        processed_ts = kafka_ts + timedelta(milliseconds=spark_delay_ms)

        rows.append({
            "message_id": f"mock_{batch_id}_{uuid.uuid4().hex[:10]}",
            "video_id": vid,
            "author": rng.choice(_AUTHORS),
            "message": raw_msg,
            "clean_message": clean_msg,
            "timestamp": event_ts,
            "collected_at": collected_ts,
            "kafka_timestamp": kafka_ts,
            "processed_at": processed_ts,
            "batch_id": batch_id,
        })

    return pd.DataFrame(rows)


def generate_mock_dataset(
    output_parquet_path: str | Path,
    metrics_dir: str | Path,
    *,
    num_batches: int = 20,
    messages_per_batch: int = 30,
    span_minutes: int = 20,
    run_id: str = "mock-demo",
    target_rate: int = 50,
    reset: bool = False,
    seed: int = 42,
) -> dict[str, int]:
    """Sinh dữ liệu Parquet + file CSV metrics chạy trọn qua inference_adapter, sink và consumerMetrics."""
    parquet_root = Path(output_parquet_path)
    metrics_root = Path(metrics_dir)

    if reset:
        if parquet_root.exists():
            shutil.rmtree(parquet_root)
        metrics_file = metrics_root / f"consumer_metrics_{run_id}.csv"
        if metrics_file.exists():
            metrics_file.unlink()

    rng = random.Random(seed)
    video_ids = list(_VIDEO_POOLS.keys())
    now_utc = datetime.now(timezone.utc)
    step_seconds = max(5.0, (span_minutes * 60.0) / max(1, num_batches))

    logger = ConsumerMetricsLogger(
        metrics_root,
        run_id=run_id,
        mode="replay",
        target_rate=target_rate,
        model_name="mock-lexicon",
    )

    total_written = 0
    for batch_idx in range(num_batches):
        # Tạo hiệu ứng tải dao động (burst ở giữa phiên)
        burst_factor = 1.6 if num_batches // 3 <= batch_idx <= (2 * num_batches) // 3 else 1.0
        batch_size = max(5, int(round(messages_per_batch * burst_factor * rng.uniform(0.8, 1.2))))
        invalid_count = rng.randint(0, max(1, batch_size // 20))
        batch_end = now_utc - timedelta(seconds=(num_batches - 1 - batch_idx) * step_seconds)

        raw_df = _build_batch_frame(
            batch_id=batch_idx,
            batch_size=batch_size,
            batch_end_time=batch_end,
            rng=rng,
            video_ids=video_ids,
            batch_window_seconds=step_seconds,
        )
        predicted_df = predict_pandas_dataframe(raw_df, backend="mock", text_col="clean_message")
        write_pandas_parquet(
            predicted_df,
            parquet_root,
            batch_id=batch_idx,
            model_name="mock-lexicon",
            processed_at=batch_end,
        )

        kafka_lat = ((predicted_df["processed_at"] - predicted_df["kafka_timestamp"]).dt.total_seconds() * 1000.0).clip(lower=0.0)
        e2e_lat = ((predicted_df["processed_at"] - predicted_df["collected_at"]).dt.total_seconds() * 1000.0).clip(lower=0.0)
        elapsed_s = rng.uniform(0.18, 0.55) * burst_factor

        logger.record_batch(
            batch_id=batch_idx,
            total_count=batch_size + invalid_count,
            valid_count=batch_size,
            elapsed_seconds=elapsed_s,
            kafka_latencies_ms=kafka_lat,
            e2e_latencies_ms=e2e_lat,
            recorded_at=batch_end,
        )
        total_written += batch_size

    return {"batches": num_batches, "messages": total_written}


def append_mock_batch(
    output_parquet_path: str | Path,
    metrics_dir: str | Path,
    *,
    batch_size: int = 30,
    run_id: str = "mock-demo",
    target_rate: int = 50,
) -> dict[str, int]:
    """Thêm 1 micro-batch mới ở thời điểm hiện tại để kiểm thử auto-refresh của Dashboard."""
    existing = read_metrics(metrics_dir, run_id=run_id)
    next_batch_id = int(existing["batch_id"].max()) + 1 if not existing.empty else 0

    rng = random.Random()
    now_utc = datetime.now(timezone.utc)
    video_ids = list(_VIDEO_POOLS.keys())
    raw_df = _build_batch_frame(
        batch_id=next_batch_id,
        batch_size=batch_size,
        batch_end_time=now_utc,
        rng=rng,
        video_ids=video_ids,
        batch_window_seconds=10.0,
    )
    predicted_df = predict_pandas_dataframe(raw_df, backend="mock", text_col="clean_message")
    write_pandas_parquet(
        predicted_df,
        output_parquet_path,
        batch_id=next_batch_id,
        model_name="mock-lexicon",
        processed_at=now_utc,
    )

    logger = ConsumerMetricsLogger(
        metrics_dir,
        run_id=run_id,
        mode="replay",
        target_rate=target_rate,
        model_name="mock-lexicon",
    )
    kafka_lat = ((predicted_df["processed_at"] - predicted_df["kafka_timestamp"]).dt.total_seconds() * 1000.0).clip(lower=0.0)
    e2e_lat = ((predicted_df["processed_at"] - predicted_df["collected_at"]).dt.total_seconds() * 1000.0).clip(lower=0.0)
    invalid_count = rng.randint(0, 2)
    logger.record_batch(
        batch_id=next_batch_id,
        total_count=batch_size + invalid_count,
        valid_count=batch_size,
        elapsed_seconds=rng.uniform(0.18, 0.45),
        kafka_latencies_ms=kafka_lat,
        e2e_latencies_ms=e2e_lat,
        recorded_at=now_utc,
    )
    return {"batch_id": next_batch_id, "messages": batch_size}


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Sinh dữ liệu Parquet và Metrics giả cho Dashboard MVP")
    parser.add_argument("--output-dir", type=Path, default=settings.output_parquet_path)
    parser.add_argument("--metrics-dir", type=Path, default=settings.metrics_dir)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--span-minutes", type=int, default=20)
    parser.add_argument("--run-id", default="mock-demo")
    parser.add_argument("--target-rate", type=int, default=settings.target_rate)
    parser.add_argument("--reset", action="store_true", help="Xóa dữ liệu cũ trước khi sinh lại")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = generate_mock_dataset(
        args.output_dir,
        args.metrics_dir,
        num_batches=args.batches,
        messages_per_batch=args.batch_size,
        span_minutes=args.span_minutes,
        run_id=args.run_id,
        target_rate=args.target_rate,
        reset=args.reset,
        seed=args.seed,
    )
    print(
        f"Đã sinh {result['messages']} tin nhắn ({result['batches']} batches) tại "
        f"{args.output_dir} và metrics tại {args.metrics_dir}"
    )


if __name__ == "__main__":
    main()
