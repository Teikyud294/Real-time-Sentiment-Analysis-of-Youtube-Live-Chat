"""Replay có run_id, produced_at và Kafka acknowledgement cho mỗi message."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from kafka import KafkaProducer

from experiments.common.run_manager import append_csv, utc_now

DOMAINS = ("esports", "football", "music")
TEXTS = ("onestar cố lênnnn", "việt nam vàooooo", "chị hát hay quá 😍")


def smoke_messages(count: int, run_id: str, start_index: int = 0,
                   seed: int = 0) -> list[dict[str, Any]]:
    """Sinh workload nhỏ có identity ổn định, không dùng timestamp YouTube cũ."""
    messages = []
    for index in range(start_index, start_index + count):
        domain_index = (index + seed) % len(DOMAINS)
        domain = DOMAINS[domain_index]
        messages.append({
            "message_id": f"{run_id}-{index:05d}",
            "video_id": f"smoke-{domain}", "domain": domain,
            "message": TEXTS[domain_index], "timestamp": utc_now(),
            "collected_at": utc_now(), "run_id": run_id,
        })
    return messages


def replay(messages: list[dict[str, Any]], topic: str, bootstrap: str,
           rate: float, run_path: Path, phase: str = "measurement",
           producer: KafkaProducer | None = None) -> dict[str, Any]:
    """Gửi theo nhịp perf_counter; chỉ đếm thành công sau Kafka ack."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    owns_producer = producer is None
    if producer is None:
        producer = KafkaProducer(bootstrap_servers=bootstrap, acks="all")
    started = time.perf_counter()
    acknowledged = 0
    failed = 0
    fields = [
        "run_id", "message_id", "domain", "attempted_at", "produced_at",
        "acknowledged_at", "status", "topic", "partition", "offset", "phase",
    ]
    try:
        for index, original in enumerate(messages):
            wait = started + index / rate - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            message = dict(original, run_id=run_path.name)
            if "workload_index" in message:
                message["message_id"] = f"{run_path.name}-{int(message['workload_index']):08d}"
            produced_at = utc_now()
            message.setdefault("timestamp", produced_at)
            message.setdefault("collected_at", produced_at)
            message["produced_at"] = produced_at
            row = {
                "run_id": run_path.name, "message_id": message["message_id"],
                "domain": message.get("domain"),
                "attempted_at": message["produced_at"],
                "produced_at": message["produced_at"],
                "acknowledged_at": None, "status": "failed",
                "topic": topic, "partition": None, "offset": None, "phase": phase,
            }
            try:
                future = producer.send(
                    topic, key=(f"workload-{int(message['workload_index']):08d}".encode("utf-8")
                                if "workload_index" in message else
                                message["message_id"].encode("utf-8")),
                    value=json.dumps(message, ensure_ascii=False).encode("utf-8"),
                )
                ack = future.get(timeout=30)
                row.update({
                    "acknowledged_at": utc_now(), "status": "acknowledged",
                    "partition": ack.partition, "offset": ack.offset,
                })
                acknowledged += 1
            except Exception:
                failed += 1
            append_csv(run_path / "producer_metrics.csv", row, fields)
    finally:
        if owns_producer:
            producer.flush()
            producer.close()
    elapsed = time.perf_counter() - started
    return {
        "loaded": len(messages), "attempted": len(messages), "phase": phase,
        "acknowledged": acknowledged, "failed": failed,
        "target_rate_messages_per_second": rate,
        "acknowledged_rate_messages_per_second": acknowledged / elapsed,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    """Chạy replay từ JSONL hoặc workload smoke vào topic được chỉ định."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--bootstrap", default="kafka:29092")
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--source-jsonl", type=Path)
    parser.add_argument("--warmup-count", type=int, default=0)
    parser.add_argument("--measurement-count", type=int)
    parser.add_argument("--phase-control-timeout", type=float, default=180)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workload-jsonl", type=Path)
    parser.add_argument("--output-root", type=Path,
                        default=Path("output/experiments"))
    args = parser.parse_args()
    run_path = args.output_root / args.run_id
    if args.warmup_count:
        if args.measurement_count is None:
            parser.error("--measurement-count is required with --warmup-count")
        producer = KafkaProducer(bootstrap_servers=args.bootstrap, acks="all")
        if args.workload_jsonl:
            with args.workload_jsonl.open(encoding="utf-8") as stream:
                workload = [json.loads(line) for line in stream if line.strip()]
            if len(workload) < args.warmup_count + args.measurement_count:
                raise ValueError("Fixed workload does not contain enough raw events")
            warmup_messages = workload[:args.warmup_count]
            measurement_messages = workload[args.warmup_count:
                                            args.warmup_count + args.measurement_count]
        else:
            warmup_messages = smoke_messages(args.warmup_count, args.run_id,
                                              seed=args.seed)
            measurement_messages = smoke_messages(args.measurement_count, args.run_id,
                args.warmup_count, args.seed)
        try:
            warmup = replay(warmup_messages, args.topic,
                            args.bootstrap, args.rate, run_path, "warmup", producer)
            print(json.dumps(warmup, ensure_ascii=False), flush=True)
            deadline = time.monotonic() + args.phase_control_timeout
            control = run_path / "measurement.start"
            while not control.exists() and time.monotonic() < deadline:
                time.sleep(.2)
            if not control.exists():
                raise TimeoutError("Warm-up completion was not confirmed")
            measurement = replay(
                measurement_messages,
                args.topic, args.bootstrap, args.rate, run_path, "measurement", producer,
            )
            print(json.dumps(measurement, ensure_ascii=False), flush=True)
        finally:
            producer.flush()
            producer.close()
        return
    if args.source_jsonl:
        with args.source_jsonl.open(encoding="utf-8") as stream:
            messages = [json.loads(line) for line in stream if line.strip()]
    else:
        messages = smoke_messages(args.count, args.run_id, seed=args.seed)
    summary = replay(messages, args.topic, args.bootstrap, args.rate, run_path)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
