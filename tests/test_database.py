"""Smoke test thật trong schema/topic riêng: python tests/test_database.py."""

from __future__ import annotations

import argparse
import json
import subprocess
import uuid
from pathlib import Path

import yaml
from dotenv import dotenv_values

from test_streaming import (
    consume_output, kafka_cli, main as streaming_smoke,
)

ROOT = Path(__file__).resolve().parents[1]


def database_run(config_path: Path) -> str:
    """Chạy một poll consumer trong container có Kafka/Postgres cùng network."""
    command = [
        "docker", "compose", "--profile", "database", "run", "--rm", "-T",
        "--no-deps", "postgres-consumer", "python", "-m",
        "src.database.consumer", "--config", f"/app/configs/{config_path.name}",
        "--once",
    ]
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", timeout=90,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    return result.stdout + result.stderr


def database_scalar(query: str) -> str:
    """Chạy truy vấn đọc trên PostgreSQL hiện có bằng psql trong container."""
    settings = dotenv_values(ROOT / ".env")
    result = subprocess.run([
        "docker", "exec", "ytblc-postgres", "psql", "-U",
        settings["POSTGRES_USER"], "-d", settings["POSTGRES_DB"],
        "-tAc", query,
    ], capture_output=True, text=True, encoding="utf-8", timeout=20)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout.strip()


def check_transaction_failure(config_path: Path, prediction: dict) -> None:
    """Gây lỗi CHECK có kiểm soát; xác nhận rollback và không commit offset."""
    probe = r'''
import json
import sys
import uuid
from types import SimpleNamespace
import yaml
from kafka import TopicPartition
from src.database.consumer import prepare_record, process_poll
from src.database.repository import PredictionRepository

config = yaml.safe_load(open(sys.argv[2], encoding="utf-8"))
payload = json.loads(sys.argv[1])
payload["output_id"] = uuid.uuid4().hex
payload["run_id"] = "transaction-retry"
message = SimpleNamespace(
    value=json.dumps(payload).encode(), key=payload["output_id"].encode(),
    topic=config["kafka"]["topic"], partition=0, offset=9999,
)
record = prepare_record(message)
bad = dict(record, output_id=uuid.uuid4().hex, confidence=1.5)
repo = PredictionRepository(config["database"])
repo.migrate()
try:
    try:
        repo.insert_batch([record, bad])
        raise AssertionError("Expected PostgreSQL CHECK failure")
    except Exception as error:
        assert "check" in str(error).lower(), str(error)
    class FailingRepository:
        def insert_batch(self, records):
            return repo.insert_batch([records[0], bad])
    class TrackingConsumer:
        commits = 0
        def commit(self, offsets):
            self.commits += 1
    consumer = TrackingConsumer()
    try:
        process_poll({TopicPartition(message.topic, 0): [message]}, FailingRepository(), consumer)
        raise AssertionError("Expected transaction failure")
    except Exception as error:
        assert "check" in str(error).lower(), str(error)
    assert consumer.commits == 0
    with repo.connection.cursor() as cursor:
        cursor.execute("SELECT count(*) FROM sentiment_predictions WHERE output_id = %s", (record["output_id"],))
        assert cursor.fetchone()[0] == 0
    repo.connection.rollback()
    assert repo.insert_batch([record]) == 1
    print("TRANSACTION_FAILURE_PASS rollback=1 kafka_commit=0 retry_inserted=1")
finally:
    repo.close()
'''
    command = [
        "docker", "compose", "--profile", "database", "run", "--rm", "-T",
        "--no-deps", "postgres-consumer", "python", "-c", probe,
        json.dumps(prediction, ensure_ascii=True), f"/app/configs/{config_path.name}",
    ]
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", timeout=90,
    )
    if result.returncode or "TRANSACTION_FAILURE_PASS" not in result.stdout:
        raise RuntimeError(result.stderr[-2500:] + result.stdout[-500:])


def main() -> None:
    """Kiểm tra insert, duplicate, run isolation, restart và rollback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-topic")
    args = parser.parse_args()
    if args.source_topic:
        predictions = consume_output(args.source_topic, 26)
    else:
        _, predictions = streaming_smoke()
    if len(predictions) != 26:
        raise RuntimeError("Expected 26 valid Spark predictions")
    suffix = uuid.uuid4().hex[:12]
    topic = f"youtube-live-chat-sentiment-db-smoke-{suffix}"
    schema = f"sentiment_smoke_{suffix}"
    config_path = ROOT / "configs" / f"database-smoke-{suffix}.yaml"
    created = kafka_cli(
        "/opt/kafka/bin/kafka-topics.sh", "--bootstrap-server",
        "localhost:9092", "--create", "--topic", topic,
        "--partitions", "1", "--replication-factor", "1",
    )
    if created.returncode:
        raise RuntimeError(created.stderr)
    config = yaml.safe_load((ROOT / "configs/database.yaml").read_text("utf-8"))
    config["kafka"].update({"topic": topic, "group_id": f"db-smoke-{suffix}"})
    config["database"]["schema"] = schema
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    try:
        payloads = [(record["output_id"], record) for record in predictions]
        # Cùng event trong run mới không phải duplicate.
        new_run = dict(predictions[0], run_id=f"{suffix}-second-run")
        payloads.extend((record["output_id"], record) for record in predictions[:5])
        payloads.append((new_run["output_id"], new_run))
        lines = [
            key + "|" + json.dumps(record, ensure_ascii=False)
            for key, record in payloads
        ]
        produced = kafka_cli(
            "/opt/kafka/bin/kafka-console-producer.sh", "--bootstrap-server",
            "localhost:9092", "--topic", topic,
            "--property", "parse.key=true", "--property", "key.separator=|",
            input_text="\n".join(lines) + "\n", timeout=45,
        )
        if produced.returncode:
            raise RuntimeError(produced.stderr)
        log = database_run(config_path)
        count = int(database_scalar(f"SELECT count(*) FROM {schema}.sentiment_predictions"))
        assert count == 27, f"Expected 27 rows, got {count}"
        assert "received=32 inserted=27 duplicate=5" in log, log[-1000:]
        mapping = database_scalar(
            f"SELECT count(*) FROM {schema}.sentiment_predictions WHERE "
            "(label=0 AND sentiment='positive') OR "
            "(label=1 AND sentiment='negative') OR "
            "(label=2 AND sentiment='neutral')"
        )
        assert int(mapping) == 27
        preserved = database_scalar(
            f"SELECT count(*) FROM {schema}.sentiment_predictions WHERE "
            "source_timestamp IS NOT NULL AND collected_at IS NOT NULL AND "
            "produced_at IS NOT NULL AND kafka_timestamp IS NOT NULL AND "
            "processed_at IS NOT NULL AND db_written_at IS NOT NULL AND "
            "probabilities ? 'positive' AND probabilities ? 'negative' AND "
            "probabilities ? 'neutral'"
        )
        assert int(preserved) == 27
        runs = database_scalar(
            f"SELECT count(*) FROM {schema}.sentiment_predictions "
            f"WHERE output_id='{new_run['output_id']}'"
        )
        assert int(runs) == 2
        offsets = kafka_cli(
            "/opt/kafka/bin/kafka-consumer-groups.sh", "--bootstrap-server",
            "localhost:9092", "--describe", "--group", f"db-smoke-{suffix}",
        )
        assert any(
            topic in line and line.split()[3] == "32"
            for line in offsets.stdout.splitlines()
        ), f"Kafka next offset is not 32: {offsets.stdout}"
        database_run(config_path)
        assert int(database_scalar(
            f"SELECT count(*) FROM {schema}.sentiment_predictions"
        )) == 27
        check_transaction_failure(config_path, predictions[0])
        assert int(database_scalar(
            f"SELECT count(*) FROM {schema}.sentiment_predictions"
        )) == 28
        poison = kafka_cli(
            "/opt/kafka/bin/kafka-console-producer.sh", "--bootstrap-server",
            "localhost:9092", "--topic", topic,
            "--property", "parse.key=true", "--property", "key.separator=|",
            input_text="invalid-key|{invalid-json\n",
        )
        assert poison.returncode == 0
        try:
            database_run(config_path)
            raise AssertionError("Invalid Kafka JSON must fail without committing")
        except RuntimeError as error:
            assert "invalid_kafka_json" in str(error)
        assert int(database_scalar(
            f"SELECT count(*) FROM {schema}.sentiment_predictions"
        )) == 28
        offsets_after_error = kafka_cli(
            "/opt/kafka/bin/kafka-consumer-groups.sh", "--bootstrap-server",
            "localhost:9092", "--describe", "--group", f"db-smoke-{suffix}",
        )
        assert any(
            topic in line and line.split()[3] == "32"
            for line in offsets_after_error.stdout.splitlines()
        ), "Invalid record advanced Kafka offset"
        print(
            f"PASS received=33 inserted=27 duplicate=5 rejected=1 failed=0 "
            f"restart=PASS rollback=PASS retry_inserted=1 "
            f"schema={schema} topic={topic}"
        )
    finally:
        config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
