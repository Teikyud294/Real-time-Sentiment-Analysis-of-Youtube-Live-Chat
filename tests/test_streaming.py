"""Smoke test Kafka thật với topic/checkpoint riêng: python tests/test_streaming.py."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("esports", "football", "music")
MESSAGES = (
    "onestar cố lênnnn", "việt nam vàooooo", "chị hát hay quá 😍",
)


def kafka_cli(*args: str, input_text: str | None = None, timeout: int = 45) -> subprocess.CompletedProcess[str]:
    """Dùng Kafka CLI trong broker để kiểm thử không phụ thuộc client Windows."""
    return subprocess.run(
        ["docker", "exec", "-i", "ytblc-kafka", *args],
        input=input_text, capture_output=True, text=True, encoding="utf-8",
        timeout=timeout,
    )


def consume_output(topic: str, expected: int) -> list[dict]:
    """Đọc từ đầu; timeout vẫn cho phép kiểm tra số bản ghi thực nhận."""
    command = [
        "/opt/kafka/bin/kafka-console-consumer.sh", "--bootstrap-server",
        "localhost:9092", "--topic", topic, "--from-beginning",
        "--max-messages", str(expected), "--timeout-ms", "10000",
    ]
    result = kafka_cli(*command, timeout=30)
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def run_consumer(input_topic: str, output_topic: str, checkpoint: str) -> str:
    """Chạy container Spark trên cùng mạng Kafka bằng available-now."""
    command = [
        "docker", "compose", "--profile", "streaming", "run", "--rm", "-T",
        "--no-deps", "spark-sentiment", "python", "-m",
        "src.streaming.spark_consumer", "--input-topic", input_topic,
        "--output-topic", output_topic, "--checkpoint", checkpoint,
        "--available-now",
    ]
    result = subprocess.run(
        command, cwd=PROJECT_ROOT, capture_output=True, text=True,
        encoding="utf-8", timeout=300,
    )
    if result.returncode:
        raise RuntimeError(f"Spark query failed:\n{result.stderr[-4000:]}")
    return result.stdout + result.stderr


def main() -> tuple[str, list[dict]]:
    """Gửi 30 input, kiểm tra 26 output, 4 lỗi và restart checkpoint."""
    suffix = uuid.uuid4().hex[:12]
    input_topic = f"youtube-live-chat-smoke-{suffix}"
    output_topic = f"youtube-live-chat-sentiment-smoke-{suffix}"
    checkpoint = f"checkpoints/spark_streaming/smoke-{suffix}"
    for topic in (input_topic, output_topic):
        created = kafka_cli(
            "/opt/kafka/bin/kafka-topics.sh", "--bootstrap-server",
            "localhost:9092", "--create", "--topic", topic,
            "--partitions", "1", "--replication-factor", "1",
        )
        if created.returncode:
            raise RuntimeError(created.stderr)
    now = datetime.now(timezone.utc).isoformat()
    payloads = []
    for index in range(26):
        domain = DOMAINS[index % 3]
        payloads.append(json.dumps({
            "message_id": f"smoke-{suffix}-{index}",
            "video_id": f"video-{domain}", "domain": domain,
            "message": MESSAGES[index % 3], "timestamp": now,
            "collected_at": now, "run_id": suffix, "produced_at": now,
        }, ensure_ascii=False))
    payloads.extend([
        "{invalid-json",
        json.dumps({"message_id": "missing", "domain": "esports", "message": "ok"}),
        json.dumps({"message_id": "bad-domain", "video_id": "v", "domain": "unknown", "message": "ok", "timestamp": now, "collected_at": now}),
        json.dumps({"message_id": "empty", "video_id": "v", "domain": "music", "message": "   ", "timestamp": now, "collected_at": now}),
    ])
    produced = kafka_cli(
        "/opt/kafka/bin/kafka-console-producer.sh", "--bootstrap-server",
        "localhost:9092", "--topic", input_topic,
        input_text="\n".join(payloads) + "\n",
    )
    if produced.returncode:
        raise RuntimeError(produced.stderr)
    received_input = kafka_cli(
        "/opt/kafka/bin/kafka-console-consumer.sh", "--bootstrap-server",
        "localhost:9092", "--topic", input_topic, "--from-beginning",
        "--max-messages", "30", "--timeout-ms", "10000",
        timeout=30,
    )
    assert len(received_input.stdout.splitlines()) == 30, "Input topic lost messages"
    log = run_consumer(input_topic, output_topic, checkpoint)
    records = consume_output(output_topic, 26)
    ids = [record["output_id"] for record in records]
    assert len(records) == 26, f"Expected 26 outputs, received {len(records)}"
    assert len(set(ids)) == 26, "Duplicate output identity"
    for record in records:
        assert record["run_id"] == suffix
        assert record["domain"] in DOMAINS
        assert record["message"] and record["clean_message"]
        assert record["message_id"].startswith(f"smoke-{suffix}-")
        assert record["video_id"] == f"video-{record['domain']}"
        assert record["timestamp"] == now
        assert record["collected_at"] == now
        assert record["produced_at"] == now
        assert record["sentiment"] == {0: "positive", 1: "negative", 2: "neutral"}[record["label"]]
        assert set(record["probabilities"]) == {"positive", "negative", "neutral"}
        assert abs(sum(record["probabilities"].values()) - 1.0) < 1e-6
        assert record["confidence"] == record["probabilities"][record["sentiment"]]
        assert record["source_topic"] == input_topic
        assert record["source_partition"] == 0
        assert record["kafka_timestamp"] and record["processed_at"]
        assert record["model_name"] == "lr"
        assert record["model_version"]
        assert record["source_offset"] is not None
    assert all(reason in log for reason in (
        "invalid_json", "missing_required_fields", "invalid_domain", "empty_raw_message",
    )), "Invalid counts missing from Spark log"
    # Không có input mới: restart cùng checkpoint không được ghi thêm output.
    run_consumer(input_topic, output_topic, checkpoint)
    after_restart = consume_output(output_topic, 27)
    assert len(after_restart) == 26, "Checkpoint restart produced duplicate output"
    print(f"PASS input=30 output=26 invalid=4 duplicate=0 checkpoint={checkpoint}")
    return output_topic, records


if __name__ == "__main__":
    main()
