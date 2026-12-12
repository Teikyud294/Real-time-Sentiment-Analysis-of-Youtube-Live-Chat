import os

from pyspark.sql import SparkSession


def process_partition(rows, model_name):
    """Tiền xử lý và dự đoán cảm xúc theo từng partition."""
    from src.streaming.preprocessing_adapter import normalize_message
    from src.inference.predictor import SentimentPredictor

    rows = list(rows)

    if not rows:
        return

    predictor = SentimentPredictor(
        model_name=model_name,
        device="cpu"
    )

    # Chuẩn hóa văn bản theo domain tương ứng
    clean_messages = [
        normalize_message(message, domain)
        for domain, message in rows
    ]

    assert all(
        isinstance(text, str) and text.strip()
        for text in clean_messages
    ), "Preprocessing trả về văn bản không hợp lệ"

    # Dự đoán toàn bộ partition theo batch
    predictions = predictor.predict_batch(clean_messages)

    assert len(predictions) == len(rows)

    # Ghép văn bản gốc, văn bản sạch và kết quả dự đoán
    for row, clean, prediction in zip(
        rows, clean_messages, predictions
    ):
        domain, raw_message = row

        yield {
            "worker_pid": os.getpid(),
            "domain": domain,
            "raw_message": raw_message,
            "clean_message": clean,
            "label": prediction["label"],
            "sentiment": prediction["sentiment"],
            "confidence": prediction["confidence"]
        }


def main():
    """Kiểm thử pipeline preprocessing và inference trên Spark."""
    spark = (
        SparkSession.builder
        .appName("SentimentPipelineSmokeTest")
        .master("local[4]")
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
        for model_name in ["lr", "nb", "rf"]:
            print(f"\n=== {model_name.upper()} ===")

            rdd = spark.sparkContext.parallelize(
                messages,
                numSlices=4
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