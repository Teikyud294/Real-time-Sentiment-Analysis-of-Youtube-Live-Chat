from functools import lru_cache

from src.inference.predictor import SentimentPredictor


@lru_cache(maxsize=1)
def get_predictor(
    model_name: str,
    device: str = "cpu",
    batch_size: int | None = None,
    num_threads: int | None = None,
) -> SentimentPredictor:
    """Khởi tạo và tái sử dụng model theo cấu hình trong mỗi Python worker."""
    predictor = SentimentPredictor(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        num_threads=num_threads,
    )
    from experiments.common.run_manager import record_worker_event

    record_worker_event("model_load", model_name=model_name)
    return predictor
