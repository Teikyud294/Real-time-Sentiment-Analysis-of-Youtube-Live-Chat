"""Producer phát lại dữ liệu chat (CSV hoặc JSONL) theo đúng schema Kafka → Spark → PostgreSQL."""

from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from kafka import KafkaProducer

DOMAINS: tuple[str, ...] = ("esports", "football", "music")
DOMAIN_ALIASES: dict[str, str] = {
    "esport": "esports",
    "esports": "esports",
    "football": "football",
    "sports": "football",
    "music": "music",
}

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = BASE_DIR / "data" / "splits" / "in-domain" / "test.csv"


def normalize_domain(raw: str | None, *, fallback: str = "esports") -> str:
    candidate = (raw or fallback).strip().lower()
    if candidate not in DOMAIN_ALIASES:
        raise ValueError(f"Domain không hợp lệ: {raw!r}. Hỗ trợ: {', '.join(DOMAINS)}")
    return DOMAIN_ALIASES[candidate]


def _load_csv_messages(
    path: Path,
    *,
    default_domain: str,
    domain_filter: str | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            text = (row.get("message") or row.get("text") or row.get("clean_message") or "").strip()
            if not text:
                continue
            domain = normalize_domain(row.get("domain"), fallback=default_domain)
            if domain_filter and domain != domain_filter:
                continue
            sample_id = (row.get("sample_id") or row.get("message_id") or f"csv-{idx:06d}").strip()
            video_id = (row.get("video_id") or f"replay-{domain}").strip()
            records.append({
                "source_id": sample_id,
                "video_id": video_id,
                "domain": domain,
                "author": (row.get("author") or "ReplayUser").strip(),
                "message": text,
            })
            if limit > 0 and len(records) >= limit:
                break
    return records


def _load_jsonl_messages(
    path: Path,
    *,
    default_domain: str,
    domain_filter: str | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for idx, raw_line in enumerate(handle):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                print(f"Invalid JSON at line {idx + 1}: {error}")
                continue
            if not isinstance(item, dict):
                continue
            text = str(item.get("message") or item.get("text") or "").strip()
            if not text:
                continue
            domain = normalize_domain(item.get("domain"), fallback=default_domain)
            if domain_filter and domain != domain_filter:
                continue
            sample_id = str(item.get("message_id") or f"jsonl-{idx:06d}").strip()
            video_id = str(item.get("video_id") or f"replay-{domain}").strip()
            records.append({
                "source_id": sample_id,
                "video_id": video_id,
                "domain": domain,
                "author": str(item.get("author") or "ReplayUser").strip(),
                "message": text,
            })
            if limit > 0 and len(records) >= limit:
                break
    return records


def load_messages(
    input_path: str | Path,
    *,
    default_domain: str = "esports",
    domain_filter: str | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Đọc dữ liệu replay từ CSV hoặc JSONL và chuẩn hóa về cùng cấu trúc đầu vào."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file replay: {path}")
    resolved_default = normalize_domain(default_domain)
    resolved_filter = normalize_domain(domain_filter) if domain_filter else None

    if path.suffix.lower() == ".csv":
        return _load_csv_messages(
            path,
            default_domain=resolved_default,
            domain_filter=resolved_filter,
            limit=limit,
        )
    return _load_jsonl_messages(
        path,
        default_domain=resolved_default,
        domain_filter=resolved_filter,
        limit=limit,
    )


def build_kafka_payload(
    item: dict[str, Any],
    *,
    run_id: str,
    index: int,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Tạo bản ghi JSON khớp đầy đủ hợp đồng của spark_consumer và database consumer."""
    ts = now_iso or datetime.now(timezone.utc).isoformat(timespec="microseconds")
    return {
        "message_id": f"{run_id}-{index:06d}",
        "video_id": item["video_id"],
        "domain": item["domain"],
        "author": item.get("author", "ReplayUser"),
        "message": item["message"],
        "timestamp": ts,
        "collected_at": ts,
        "produced_at": ts,
        "run_id": run_id,
    }


def create_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
        max_request_size=10485760,
    )


def handle_process(
    producer: KafkaProducer,
    data: list[dict[str, Any]],
    *,
    topic: str,
    rate: float,
    run_id: str,
    loop: bool = False,
) -> dict[str, Any]:
    if rate <= 0:
        raise ValueError("rate phải > 0")
    if not data:
        raise ValueError("Không có tin nhắn hợp lệ để replay.")

    total_sent = 0
    total_failed = 0
    stats_lock = threading.Lock()

    def on_success(metadata):
        nonlocal total_sent
        with stats_lock:
            total_sent += 1

    def on_error(error):
        nonlocal total_failed
        with stats_lock:
            total_failed += 1
        print(f"Send failed: {error}")

    interval = 1.0 / rate
    start_time = time.perf_counter()
    next_send_time = start_time
    idx = 0

    try:
        while True:
            for item in data:
                wait_time = next_send_time - time.perf_counter()
                if wait_time > 0:
                    time.sleep(wait_time)

                payload = build_kafka_payload(item, run_id=run_id, index=idx)
                try:
                    future = producer.send(
                        topic,
                        key=payload["message_id"].encode("utf-8"),
                        value=payload,
                    )
                    future.add_callback(on_success)
                    future.add_errback(on_error)
                except Exception as error:
                    on_error(error)

                idx += 1
                next_send_time += interval

            if not loop:
                break

        producer.flush()
    except KeyboardInterrupt:
        print("\nĐã dừng replay theo yêu cầu người dùng.")
    finally:
        producer.flush()
        producer.close()

    elapsed = max(1e-6, time.perf_counter() - start_time)
    actual_rate = total_sent / elapsed

    print("\n========== REPLAY PRODUCER SUMMARY ==========")
    print(f"Run ID       : {run_id}")
    print(f"Topic        : {topic}")
    print(f"Total queued : {idx}")
    print(f"Total sent   : {total_sent}")
    print(f"Total failed : {total_failed}")
    print(f"Elapsed time : {elapsed:.2f} seconds")
    print(f"Target rate  : {rate} msg/s")
    print(f"Actual rate  : {actual_rate:.2f} msg/s")
    print("=============================================")

    return {
        "run_id": run_id,
        "topic": topic,
        "queued": idx,
        "sent": total_sent,
        "failed": total_failed,
        "elapsed_s": elapsed,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Replay dữ liệu chat vào Kafka để demo/test.")
    parser.add_argument("--input", type=Path, default=Path(os.getenv("REPLAY_FILE") or DEFAULT_INPUT))
    parser.add_argument("--rate", type=float, default=float(os.getenv("TARGET_RATE") or 10.0))
    parser.add_argument("--limit", type=int, default=0, help="Số tin tối đa (0 = đọc toàn bộ file)")
    parser.add_argument("--domain", default=None, help="Lọc/mặc định domain: esports, football, music")
    parser.add_argument("--topic", default=os.getenv("TOPIC_NAME") or "youtube-live-chat")
    parser.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS") or "127.0.0.1:9092")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--loop", action="store_true", help="Lặp lại liên tục cho đến khi Ctrl+C")
    args = parser.parse_args()

    default_domain = normalize_domain(os.getenv("CHAT_DOMAIN") or "esports")
    domain_filter = normalize_domain(args.domain) if args.domain else None
    run_id = args.run_id or f"demo-replay-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

    data = load_messages(
        args.input,
        default_domain=domain_filter or default_domain,
        domain_filter=domain_filter,
        limit=max(0, args.limit),
    )
    producer = create_producer(args.bootstrap)
    handle_process(
        producer,
        data,
        topic=args.topic,
        rate=args.rate,
        run_id=run_id,
        loop=args.loop,
    )


if __name__ == "__main__":
    main()
