"""StreamingQueryListener ghi raw progress của PySpark 3.5.6."""

from __future__ import annotations

import json
from pathlib import Path

from pyspark.sql.streaming import StreamingQueryListener

from experiments.common.run_manager import append_jsonl, utc_now


class ProgressRecorder(StreamingQueryListener):
    """Ghi lifecycle và progress; không suy diễn metric không có trong Spark."""

    def __init__(self, path: Path, experimental_run_id: str) -> None:
        """Giữ riêng run_id thực nghiệm với query runId của Spark."""
        super().__init__()
        self.path = path
        self.experimental_run_id = experimental_run_id

    def onQueryStarted(self, event: object) -> None:
        """Ghi query ID và Spark run ID khi query bắt đầu."""
        append_jsonl(self.path, {
            "event": "started", "recorded_at": utc_now(),
            "experimental_run_id": self.experimental_run_id,
            "query_id": str(event.id), "spark_run_id": str(event.runId),
        })

    def onQueryProgress(self, event: object) -> None:
        """Lưu nguyên progress JSON để kiểm tra offset và duration về sau."""
        append_jsonl(self.path, {
            "event": "progress", "recorded_at": utc_now(),
            "experimental_run_id": self.experimental_run_id,
            "progress": json.loads(event.progress.json),
        })

    def onQueryTerminated(self, event: object) -> None:
        """Ghi trạng thái kết thúc và exception nếu Spark cung cấp."""
        append_jsonl(self.path, {
            "event": "terminated", "recorded_at": utc_now(),
            "experimental_run_id": self.experimental_run_id,
            "query_id": str(event.id), "exception": event.exception,
        })

    def onQueryIdle(self, event: object) -> None:
        """Ghi idle event nếu PySpark runtime phát sinh sự kiện này."""
        append_jsonl(self.path, {
            "event": "idle", "recorded_at": utc_now(),
            "experimental_run_id": self.experimental_run_id,
            "query_id": str(event.id),
        })

    def record_query_exit(self, query: object) -> None:
        """Ghi trạng thái query tại driver sau awaitTermination, kể cả khi callback đến trễ."""
        error = query.exception()
        append_jsonl(self.path, {
            "event": "query_exit_observed", "recorded_at": utc_now(),
            "experimental_run_id": self.experimental_run_id,
            "query_id": str(query.id), "spark_run_id": str(query.runId),
            "is_active": query.isActive,
            "status": "failed" if error else "completed",
            "exception": str(error) if error else None,
        })
