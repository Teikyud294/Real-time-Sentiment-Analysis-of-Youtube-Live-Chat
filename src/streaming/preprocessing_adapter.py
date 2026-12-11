"""Dùng chung một pipeline tiền xử lý trong mỗi Spark Python worker."""

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from src.preprocessing.pipeline import PreprocessingPipeline

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


@lru_cache(maxsize=4)
def _worker_pipeline(dictionary_dir: str | Path | None = None) -> PreprocessingPipeline:
    """Nạp từ điển một lần cho mỗi đường dẫn trong worker."""
    if dictionary_dir is not None:
        dictionary_dir = Path(dictionary_dir)
        if not dictionary_dir.is_absolute():
            dictionary_dir = Path(__file__).resolve().parents[2] / dictionary_dir
    pipeline = PreprocessingPipeline(dictionary_dir=dictionary_dir)
    from experiments.common.run_manager import record_worker_event

    record_worker_event("preprocessing_load")
    return pipeline


def normalize_message(
    message: str | None,
    domain: str,
    dictionary_dir: str | Path | None = None,
) -> str | None:
    """Trả clean_message dạng str; giữ None cho bản ghi Spark null."""
    if message is None:
        return None
    return _worker_pipeline(dictionary_dir).process(message, domain)


def normalize_spark_dataframe(
    dataframe: 'DataFrame', domain: str = 'ESPORTS', message_column: str = 'message',
    output_column: str = 'clean_message',
    dictionary_dir: str | Path | None = None,
) -> 'DataFrame':
    """Thêm cột clean_message bằng UDF dùng pipeline được cache trong worker."""
    from pyspark.sql.functions import col, udf
    from pyspark.sql.types import StringType

    normalize = udf(lambda message: normalize_message(message, domain, dictionary_dir), StringType())
    return dataframe.withColumn(output_column, normalize(col(message_column)))
