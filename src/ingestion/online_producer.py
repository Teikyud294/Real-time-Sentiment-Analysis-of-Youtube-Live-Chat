"""Producer thu thập bình luận trực tiếp từ YouTube Live Chat và đẩy vào Kafka."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import json
import pytchat
from dotenv import load_dotenv
from kafka import KafkaProducer

from src.schemas.schema import LiveChatMessage

DOMAINS: tuple[str, ...] = ("esports", "football", "music")
DOMAIN_ALIASES: dict[str, str] = {
    "esport": "esports",
    "esports": "esports",
    "football": "football",
    "sports": "football",
    "music": "music",
}

BASE_DIR = Path(__file__).resolve().parents[2]
LOG_DIR = BASE_DIR / "monitoring"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / "online-producer.log", encoding="utf-8")],
)
logger = logging.getLogger(__name__)


def normalize_domain(raw: str) -> str:
    key = (raw or "").strip().lower()
    if key not in DOMAIN_ALIASES:
        raise ValueError(f"Domain không hợp lệ: {raw!r}. Hỗ trợ: {', '.join(DOMAINS)}")
    return DOMAIN_ALIASES[key]


def create_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
        max_request_size=10485760,
    )


def send_message(producer: KafkaProducer, topic: str, key: bytes, value: dict, on_success=None, on_error=None):
    try:
        future = producer.send(topic, key=key, value=value)
        if on_success:
            future.add_callback(on_success)
        if on_error:
            future.add_errback(on_error)
        return future
    except Exception as error:
        if on_error:
            on_error(error)
        else:
            logger.error("Message failed: %s", error)
        return None


def handle_online_stream(
    producer: KafkaProducer,
    video_id: str,
    topic: str,
    *,
    domain: str = "esports",
    run_id: str | None = None,
    seektime: int = -1,
    fast: bool = False,
) -> None:
    if seektime < -1:
        raise ValueError(f"seektime phải >= -1, nhận được: {seektime}")
    resolved_domain = normalize_domain(domain)
    resolved_run_id = run_id or f"live-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    logger.info(
        "START ONLINE STREAMING - Video ID: %s | Domain: %s | Run ID: %s | Topic: %s | Seektime: %s | Fast: %s",
        video_id,
        resolved_domain,
        resolved_run_id,
        topic,
        seektime,
        fast,
    )

    total_crawled = 0
    total_sent = 0
    total_failed = 0
    stats_lock = threading.Lock()
    last_log_time = time.perf_counter()

    def on_success(metadata):
        nonlocal total_sent
        with stats_lock:
            total_sent += 1

    def on_error(error):
        nonlocal total_failed
        with stats_lock:
            total_failed += 1
        logger.error("Send failed: %s", error)

    chat = None
    start_time = time.perf_counter()

    try:
        chat = pytchat.create(video_id=video_id, seektime=seektime)

        while chat.is_alive():
            batch = chat.get()
            items = batch.items if fast else batch.sync_items()
            for item in items:
                now_iso = datetime.now(timezone.utc).isoformat(timespec="microseconds")
                record = LiveChatMessage.format_Message(
                    item,
                    video_id,
                    domain=resolved_domain,
                    run_id=resolved_run_id,
                    produced_at=now_iso,
                )
                total_crawled += 1
                send_message(
                    producer,
                    topic,
                    video_id.encode("utf-8"),
                    record,
                    on_success,
                    on_error,
                )

            now = time.perf_counter()
            if total_crawled > 0 and (total_crawled % 25 == 0 or now - last_log_time >= 5.0):
                logger.info(
                    "ONLINE PROGRESS - crawled=%d sent=%d failed=%d",
                    total_crawled,
                    total_sent,
                    total_failed,
                )
                last_log_time = now

            time.sleep(0.5)

    except KeyboardInterrupt:
        logger.info("STOP ONLINE PRODUCER BY USER!")

    except Exception as exc:
        logger.exception("ERROR WHILE STREAMING DATA - %s: %s", video_id, exc)

    finally:
        if chat is not None:
            try:
                chat.terminate()
            except Exception:
                pass
        producer.flush()
        producer.close()
        logger.info("FINISH ONLINE STREAMING")

    elapsed = time.perf_counter() - start_time
    actual_rate = total_sent / elapsed if elapsed > 0 else 0.0

    print("\n========== ONLINE PRODUCER SUMMARY ==========")
    print(f"Video ID     : {video_id}")
    print(f"Domain       : {resolved_domain}")
    print(f"Run ID       : {resolved_run_id}")
    print(f"Seektime     : {seektime}s (fast={fast})")
    print(f"Topic        : {topic}")
    print(f"Total crawled: {total_crawled}")
    print(f"Total sent   : {total_sent}")
    print(f"Total failed : {total_failed}")
    print(f"Elapsed time : {elapsed:.2f} seconds")
    print(f"Actual rate  : {actual_rate:.2f} msg/s")
    print("=============================================")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Thu thập YouTube Live Chat và đẩy vào Kafka.")
    parser.add_argument("--video-id", default=os.getenv("VIDEO_ID", "").strip())
    parser.add_argument("--domain", default=os.getenv("CHAT_DOMAIN", "esports"))
    parser.add_argument("--topic", default=os.getenv("TOPIC_NAME", "youtube-live-chat"))
    parser.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--seektime",
        type=int,
        default=-1,
        help="Tua VOD tới giây thứ N (mặc định -1 = từ đầu VOD / live hiện tại)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Đẩy chat nhanh không chờ khoảng lặng theo timestamp gốc của buổi live",
    )
    args = parser.parse_args()

    if not args.video_id:
        raise ValueError("Thiếu --video-id hoặc biến môi trường VIDEO_ID trong .env")
    if not args.topic:
        raise ValueError("Thiếu --topic hoặc biến môi trường TOPIC_NAME")
    if not args.bootstrap:
        raise ValueError("Thiếu --bootstrap hoặc biến môi trường KAFKA_BOOTSTRAP_SERVERS")
    if args.seektime < -1:
        raise ValueError("--seektime phải >= -1")

    domain = normalize_domain(args.domain)
    kafka_producer = create_producer(args.bootstrap)
    handle_online_stream(
        kafka_producer,
        args.video_id,
        args.topic,
        domain=domain,
        run_id=args.run_id,
        seektime=args.seektime,
        fast=args.fast,
    )


if __name__ == "__main__":
    main()
