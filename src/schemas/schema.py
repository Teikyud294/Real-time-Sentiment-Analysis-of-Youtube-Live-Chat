import emoji
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict
from pyspark.sql.types import StructType, StructField, StringType


@dataclass(frozen=True)
class LiveChatMessage:
    """Data contract chuẩn cho mỗi bản ghi chat đẩy vào Kafka."""
    message_id: str
    video_id: str
    author: str
    message: str
    timestamp: str
    collected_at: str


    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


    @staticmethod
    def extract_rawText(item: Any) -> str:
        if not hasattr(item, "messageEx") or not item.messageEx:
            raw_text = str(getattr(item, "message", "") or "")
            return emoji.emojize(raw_text, language="alias")

        parts = []
        for part in item.messageEx:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                emoji_txt = part.get("txt") or ""
                parts.append(emoji_txt)
        
        raw_text = "".join(parts)
        return emoji.emojize(raw_text, language="alias")


    @classmethod
    def format_Message(
        cls,
        item: Any,
        video_id: str,
        *,
        domain: str | None = None,
        run_id: str | None = None,
        produced_at: str | None = None,
    ) -> Dict[str, Any]:
        record = cls(
            message_id=str(item.id),
            video_id=str(video_id),
            author=str(getattr(getattr(item, "author", None), "name", "Unknown") or "Unknown"),
            message=cls.extract_rawText(item),
            timestamp=str(item.datetime),
            collected_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        )
        payload = record.to_dict()
        if domain is not None:
            payload["domain"] = domain
        if run_id is not None:
            payload["run_id"] = run_id
        if produced_at is not None:
            payload["produced_at"] = produced_at
        return payload



SPARK_SCHEMA = StructType([
    StructField("message_id", StringType(), True),
    StructField("video_id", StringType(), True),
    StructField("author", StringType(), True),
    StructField("message", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("collected_at", StringType(), True),
    StructField("domain", StringType(), True),
    StructField("run_id", StringType(), True),
    StructField("produced_at", StringType(), True),
    StructField("_corrupt_record", StringType(), True),
])
