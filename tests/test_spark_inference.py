import os

from pyspark.sql import SparkSession


def predict_partition(rows, model_name):
    """Load model một lần và dự đoán dữ liệu trong từng partition."""
    from src.inference.predictor import SentimentPredictor

    predictor = SentimentPredictor(
        model_name=model_name,
        device="cpu"
    )

    messages = list(rows)

    if not messages:
        return

    results = predictor.predict_batch(messages)

    assert len(results) == len(messages)

    for message, result in zip(messages, results):
        yield {
            "worker_pid": os.getpid(),
            "message": message,
            "label": result["label"],
            "sentiment": result["sentiment"],
            "confidence": result["confidence"]
        }


def main():
    """Kiểm tra khả năng inference của các model trên Spark workers."""
    spark = (
        SparkSession.builder
        .appName("SentimentInferenceSmokeTest")
        .master("local[4]")
        .config("spark.python.worker.reuse", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    messages = [
        "Việt Nam cố lên",
        "đá quá tệ",
        "trận đấu bắt đầu rồi",
        "hát hay quá",
        "chơi chán thật",
        "đang xem livestream",
        "quá xuất sắc",
        "thất vọng thật sự"
    ]

    try:
        for model_name in ["lr", "nb", "rf"]:
            print(f"\n=== {model_name.upper()} ===")

            rdd = spark.sparkContext.parallelize(
                messages,
                numSlices=4
            )

            results = rdd.mapPartitions(
                lambda rows: predict_partition(rows, model_name)
            ).collect()

            assert len(results) == len(messages)

            for result in results:
                print(result)

            workers = {
                result["worker_pid"]
                for result in results
            }

            print("Workers:", len(workers))
            print("Messages:", len(results))
            print(f"{model_name.upper()}: PASS")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()