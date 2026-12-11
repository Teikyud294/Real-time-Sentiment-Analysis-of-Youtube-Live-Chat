import os
import sys
import time

from pyspark.sql import SparkSession


def process_partition(rows, model_name: str):
    """Tiền xử lý và dự đoán cảm xúc trong Spark worker."""
    from src.streaming.preprocessing_adapter import normalize_message
    from src.streaming.inference_adapter import get_predictor

    rows = list(rows)

    if not rows:
        return

    # Load model và tái sử dụng trong worker
    predictor = get_predictor(model_name, device="cpu")

    # Tiền xử lý theo domain
    clean_messages = [
        normalize_message(message, domain)
        for domain, message in rows
    ]

    assert all(
        isinstance(text, str) and text.strip()
        for text in clean_messages
    )

    # Đo thời gian dự đoán của batch
    start = time.perf_counter()
    predictions = predictor.predict_batch(clean_messages)
    elapsed = time.perf_counter() - start

    assert len(predictions) == len(rows)

    # Ghép dữ liệu đầu vào với kết quả dự đoán
    for row, clean, result in zip(
        rows, clean_messages, predictions
    ):
        domain, raw_message = row

        yield {
            "worker_pid": os.getpid(),
            "domain": domain,
            "raw_message": raw_message,
            "clean_message": clean,
            "label": result["label"],
            "sentiment": result["sentiment"],
            "confidence": result["confidence"],
            "batch_inference_ms": round(elapsed * 1000, 3)
        }



def process_partition(rows, model_name: str):
    """Tiền xử lý và dự đoán cảm xúc trong Spark worker."""
    from src.streaming.preprocessing_adapter import normalize_message
    from src.streaming.inference_adapter import get_predictor

    rows = list(rows)

    if not rows:
        return

    predictor = get_predictor(model_name)

    # Tiền xử lý theo domain của từng bình luận
    clean_messages = [
        normalize_message(message, domain)
        for domain, message in rows
    ]

    assert all(
        isinstance(text, str) and text.strip()
        for text in clean_messages
    )

    # Đo thời gian inference của batch
    start = time.perf_counter()

    predictions = predictor.predict_batch(clean_messages)

    elapsed = time.perf_counter() - start

    assert len(predictions) == len(rows)

    # Ghép dữ liệu gốc với kết quả phân loại
    for row, clean, result in zip(
        rows, clean_messages, predictions
    ):
        domain, raw_message = row

        yield {
            "worker_pid": os.getpid(),
            "domain": domain,
            "raw_message": raw_message,
            "clean_message": clean,
            "label": result["label"],
            "sentiment": result["sentiment"],
            "confidence": result["confidence"],
            "batch_inference_ms": round(elapsed * 1000, 3)
        }


def main():
    """Kiểm thử một Transformer trong môi trường Spark."""
    model_name = sys.argv[1]

    spark = (
        SparkSession.builder
        .appName(f"TransformerSmokeTest-{model_name}")
        .config("spark.python.worker.reuse", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    messages = [
        ("esports", "onestar cố lênnnn"),
        ("esports", "đánh chán vcl"),
        ("esports", "SGP vs FPT"),
        ("football", "việt nam vàooooo"),
        ("football", "đá tệ quá tr"),
        ("football", "phút 90 rồi mn"),
        ("music", "chị hát hay quá 😍"),
        ("music", "hát chán thật :((("),
        ("music", "Sơn Tùng M-TP")
    ]

    try:
        rdd = spark.sparkContext.parallelize(
            messages,
            numSlices=1
        )

        results = rdd.mapPartitions(
            lambda rows: process_partition(
                rows, model_name
            )
        ).collect()

        assert len(results) == len(messages)

        for result in results:
            print(result)

        print("Messages:", len(results))
        print(f"{model_name.upper()}: PASS")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()