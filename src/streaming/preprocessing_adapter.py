"""Spark adapter: one reusable pipeline per Python worker."""
from functools import lru_cache
from typing import TYPE_CHECKING

from src.preprocessing.pipeline import PreprocessingPipeline

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


@lru_cache(maxsize=4)
def _worker_pipeline(dictionary_dir: str | None = None) -> PreprocessingPipeline:
    return PreprocessingPipeline(dictionary_dir)


def normalize_message(message: str | None, domain: str, dictionary_dir: str | None = None) -> str | None:
    if message is None:
        return None
    return _worker_pipeline(dictionary_dir).clean_for_model(message, domain)


def normalize_spark_dataframe(
    dataframe: 'DataFrame', domain: str = 'ESPORTS', message_column: str = 'message',
    output_column: str = 'clean_message', dictionary_dir: str | None = None,
) -> 'DataFrame':
    from pyspark.sql.functions import col, udf
    from pyspark.sql.types import StringType

    normalize = udf(lambda message: normalize_message(message, domain, dictionary_dir), StringType())
    return dataframe.withColumn(output_column, normalize(col(message_column)))
