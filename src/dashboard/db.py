"""Tầng truy vấn PostgreSQL và tổng hợp số liệu cho Streamlit Dashboard."""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg import errors as pg_errors
from psycopg import sql

SENTIMENT_LABELS: tuple[str, ...] = ("positive", "negative", "neutral")
VALID_DOMAINS: tuple[str, ...] = ("esports", "football", "music")
DISPLAY_TZ = "Asia/Ho_Chi_Minh"

PREDICTION_COLUMNS: tuple[str, ...] = (
    "id",
    "message_id",
    "video_id",
    "domain",
    "message",
    "clean_message",
    "sentiment",
    "confidence",
    "model_name",
    "model_version",
    "run_id",
    "collected_at",
    "produced_at",
    "kafka_timestamp",
    "processed_at",
    "db_written_at",
    "kafka_to_spark_ms",
    "spark_to_db_ms",
    "e2e_latency_ms",
)

TIMESTAMP_COLUMNS: tuple[str, ...] = (
    "collected_at",
    "produced_at",
    "kafka_timestamp",
    "processed_at",
    "db_written_at",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "id",
    "confidence",
    "kafka_to_spark_ms",
    "spark_to_db_ms",
    "e2e_latency_ms",
)


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Biến môi trường {name} phải là số nguyên, nhận được: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"Biến môi trường {name} phải >= {minimum}, nhận được: {value}")
    return value


@dataclass(frozen=True)
class PostgresConfig:
    """Thông số kết nối PostgreSQL cho Dashboard."""

    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = "ytblc"
    user: str = "ytblc"
    password: str = "ytblc"
    schema: str = "public"
    refresh_seconds: int = 5

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> PostgresConfig:
        if env_file is not None:
            load_dotenv(env_file, override=True)
        else:
            load_dotenv()

        return cls(
            host=(os.getenv("POSTGRES_HOST") or "127.0.0.1").strip(),
            port=_env_int("POSTGRES_PORT", 5432, minimum=1),
            dbname=(os.getenv("POSTGRES_DB") or "ytblc").strip(),
            user=(os.getenv("POSTGRES_USER") or "ytblc").strip(),
            password=os.getenv("POSTGRES_PASSWORD") or "ytblc",
            schema=(os.getenv("POSTGRES_SCHEMA") or "public").strip() or "public",
            refresh_seconds=_env_int("DASHBOARD_REFRESH_SECONDS", 5, minimum=1),
        )


_T = TypeVar("_T")
_THREAD_LOCAL = threading.local()


def _resolve_connect_host(host: str) -> str:
    """Trên Windows, tránh 'localhost' thử IPv6 ::1 mất ~5s khi Docker chỉ bind IPv4 127.0.0.1."""
    cleaned = (host or "").strip()
    if sys.platform == "win32" and cleaned.lower() == "localhost":
        return "127.0.0.1"
    return cleaned or "127.0.0.1"


def _connect(cfg: PostgresConfig, *, timeout: int = 3) -> psycopg.Connection[Any]:
    return psycopg.connect(
        host=_resolve_connect_host(cfg.host),
        port=cfg.port,
        dbname=cfg.dbname,
        user=cfg.user,
        password=cfg.password,
        connect_timeout=timeout,
        autocommit=True,
    )


def _conn_key(cfg: PostgresConfig) -> tuple[str, int, str, str, str]:
    return (_resolve_connect_host(cfg.host), cfg.port, cfg.dbname, cfg.user, cfg.password)


def _drop_cached_connection() -> None:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    _THREAD_LOCAL.conn = None
    _THREAD_LOCAL.key = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def _get_connection(cfg: PostgresConfig, *, timeout: int = 3) -> psycopg.Connection[Any]:
    key = _conn_key(cfg)
    conn = getattr(_THREAD_LOCAL, "conn", None)
    cached_key = getattr(_THREAD_LOCAL, "key", None)
    if conn is not None and not conn.closed and cached_key == key:
        return conn
    _drop_cached_connection()
    conn = _connect(cfg, timeout=timeout)
    _THREAD_LOCAL.conn = conn
    _THREAD_LOCAL.key = key
    return conn


def _run_read(cfg: PostgresConfig, fn: Callable[[psycopg.Connection[Any]], _T]) -> _T:
    """Chạy truy vấn chỉ đọc trên kết nối tái sử dụng theo thread; tự kết nối lại 1 lần nếu rớt."""
    for attempt in range(2):
        conn = _get_connection(cfg, timeout=3)
        try:
            return fn(conn)
        except (psycopg.OperationalError, psycopg.InterfaceError):
            _drop_cached_connection()
            if attempt == 1:
                raise
    raise RuntimeError("Unreachable")


def _table_ident(schema: str) -> sql.Composed:
    return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier("sentiment_predictions"))


def check_connection(cfg: PostgresConfig) -> tuple[bool, str]:
    """Kiểm tra kết nối PostgreSQL và sự tồn tại của bảng sentiment_predictions."""
    def _query(conn: psycopg.Connection[Any]) -> tuple[bool, str]:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT to_regclass(%s) IS NOT NULL",
                (f"{cfg.schema}.sentiment_predictions",),
            )
            row = cur.fetchone()
            has_table = bool(row and row[0])
            if not has_table:
                return True, (
                    f"Đã kết nối {cfg.host}:{cfg.port}/{cfg.dbname}, "
                    f"nhưng chưa có bảng {cfg.schema}.sentiment_predictions (chờ postgres-consumer khởi tạo)."
                )
            cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(_table_ident(cfg.schema)))
            count_row = cur.fetchone()
            total = int(count_row[0]) if count_row else 0
            return True, f"Kết nối OK ({cfg.host}:{cfg.port}/{cfg.dbname} · {total:,} bản ghi)"

    try:
        return _run_read(cfg, _query)
    except Exception as exc:
        return False, f"Không kết nối được PostgreSQL ({cfg.host}:{cfg.port}/{cfg.dbname}): {exc}"


def fetch_filter_options(cfg: PostgresConfig) -> dict[str, Any]:
    """Lấy danh sách giá trị distinct cho bộ lọc sidebar."""
    empty = {
        "run_ids": [],
        "domains": list(VALID_DOMAINS),
        "video_ids": [],
        "model_names": [],
        "table_ready": False,
        "error": None,
    }
    table = _table_ident(cfg.schema)

    def _query(conn: psycopg.Connection[Any]) -> dict[str, Any]:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    "SELECT DISTINCT COALESCE(run_id, '') AS val FROM {} "
                    "WHERE COALESCE(run_id, '') <> '' ORDER BY val"
                ).format(table)
            )
            run_ids = [str(r[0]) for r in cur.fetchall()]

            cur.execute(
                sql.SQL("SELECT DISTINCT domain FROM {} ORDER BY domain").format(table)
            )
            domains = [str(r[0]) for r in cur.fetchall() if r[0]] or list(VALID_DOMAINS)

            cur.execute(
                sql.SQL("SELECT DISTINCT video_id FROM {} ORDER BY video_id").format(table)
            )
            video_ids = [str(r[0]) for r in cur.fetchall() if r[0]]

            cur.execute(
                sql.SQL("SELECT DISTINCT model_name FROM {} ORDER BY model_name").format(table)
            )
            model_names = [str(r[0]) for r in cur.fetchall() if r[0]]
        return {
            "run_ids": run_ids,
            "domains": domains,
            "video_ids": video_ids,
            "model_names": model_names,
            "table_ready": True,
            "error": None,
        }

    try:
        return _run_read(cfg, _query)
    except pg_errors.UndefinedTable:
        return empty
    except Exception as exc:
        empty["error"] = str(exc)
        return empty


def fetch_dashboard_metadata(cfg: PostgresConfig) -> tuple[bool, str, dict[str, Any]]:
    """Kiểm tra kết nối và lấy toàn bộ tùy chọn bộ lọc trong 1 lần mở kết nối."""
    ok, detail = check_connection(cfg)
    if not ok:
        return False, detail, {
            "run_ids": [],
            "domains": list(VALID_DOMAINS),
            "video_ids": [],
            "model_names": [],
            "table_ready": False,
            "error": detail,
        }
    return True, detail, fetch_filter_options(cfg)


def _build_where_clauses(
    *,
    run_id: str | None = None,
    domains: Sequence[str] | None = None,
    video_id: str | None = None,
    sentiments: Sequence[str] | None = None,
    keyword: str | None = None,
) -> tuple[list[sql.Composable], list[Any]]:
    clauses: list[sql.Composable] = []
    params: list[Any] = []

    if run_id:
        clauses.append(sql.SQL("run_id = %s"))
        params.append(run_id)
    if domains:
        domain_list = [str(d).strip().lower() for d in domains if str(d).strip()]
        if domain_list:
            clauses.append(sql.SQL("domain = ANY(%s)"))
            params.append(domain_list)
    if video_id:
        clauses.append(sql.SQL("video_id = %s"))
        params.append(video_id)
    if sentiments:
        sent_list = [str(s).strip().lower() for s in sentiments if str(s).strip()]
        if sent_list:
            clauses.append(sql.SQL("sentiment = ANY(%s)"))
            params.append(sent_list)
    if keyword and keyword.strip():
        pattern = f"%{keyword.strip()}%"
        clauses.append(sql.SQL("(message ILIKE %s OR clean_message ILIKE %s)"))
        params.extend([pattern, pattern])

    return clauses, params


def fetch_predictions(
    cfg: PostgresConfig,
    *,
    run_id: str | None = None,
    domains: Sequence[str] | None = None,
    video_id: str | None = None,
    sentiments: Sequence[str] | None = None,
    window_minutes: int | None = None,
    keyword: str | None = None,
    limit: int = 5000,
) -> pd.DataFrame:
    """Truy vấn dự đoán và độ trễ từ PostgreSQL theo bộ lọc."""
    table = _table_ident(cfg.schema)
    clauses, params = _build_where_clauses(
        run_id=run_id,
        domains=domains,
        video_id=video_id,
        sentiments=sentiments,
        keyword=keyword,
    )
    where_base = (
        sql.SQL(" WHERE ") + sql.SQL(" AND ").join(clauses)
        if clauses
        else sql.SQL("")
    )

    if window_minutes is not None and window_minutes > 0:
        # Lọc tương đối theo bản ghi mới nhất (dùng index id DESC) để tạm dừng replay không làm trống màn hình.
        window_clause = sql.SQL(
            "db_written_at >= (SELECT db_written_at FROM {}{} ORDER BY id DESC LIMIT 1) - make_interval(mins => %s)"
        ).format(table, where_base)
        full_clauses = [*clauses, window_clause]
        full_params = [*params, *params, int(window_minutes)]
    else:
        full_clauses = clauses
        full_params = list(params)

    where_sql = (
        sql.SQL(" WHERE ") + sql.SQL(" AND ").join(full_clauses)
        if full_clauses
        else sql.SQL("")
    )

    query = sql.SQL(
        """
        SELECT
            id,
            message_id,
            video_id,
            domain,
            message,
            clean_message,
            sentiment,
            confidence,
            model_name,
            model_version,
            run_id,
            collected_at,
            produced_at,
            kafka_timestamp,
            processed_at,
            db_written_at,
            GREATEST(0.0, EXTRACT(EPOCH FROM (processed_at - kafka_timestamp)) * 1000.0) AS kafka_to_spark_ms,
            GREATEST(0.0, EXTRACT(EPOCH FROM (db_written_at - processed_at)) * 1000.0) AS spark_to_db_ms,
            GREATEST(0.0, EXTRACT(EPOCH FROM (db_written_at - COALESCE(produced_at, collected_at))) * 1000.0) AS e2e_latency_ms
        FROM {}
        {}
        ORDER BY id DESC
        LIMIT %s
        """
    ).format(table, where_sql)

    def _query(conn: psycopg.Connection[Any]) -> tuple[list[Any], list[str]]:
        with conn.cursor() as cur:
            cur.execute(query, (*full_params, max(1, int(limit))))
            return cur.fetchall(), [desc[0] for desc in cur.description]

    try:
        rows, col_names = _run_read(cfg, _query)
    except pg_errors.UndefinedTable:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    if not rows:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    df = pd.DataFrame(rows, columns=col_names)
    for col_name in PREDICTION_COLUMNS:
        if col_name not in df.columns:
            df[col_name] = np.nan
    for col_name in TIMESTAMP_COLUMNS:
        df[col_name] = pd.to_datetime(df[col_name], utc=True, errors="coerce")
    for col_name in NUMERIC_COLUMNS:
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")

    df["sentiment"] = df["sentiment"].fillna("neutral").astype(str).str.lower()
    df["domain"] = df["domain"].fillna("unknown").astype(str).str.lower()
    df["run_id"] = df["run_id"].fillna("").astype(str)
    return df[list(PREDICTION_COLUMNS)].reset_index(drop=True)


def _pick_event_time(df: pd.DataFrame) -> pd.Series:
    for col_name in ("db_written_at", "processed_at", "kafka_timestamp"):
        if col_name in df.columns:
            series = pd.to_datetime(df[col_name], utc=True, errors="coerce")
            if series.notna().any():
                return series
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")


def compute_sentiment_breakdown(df: pd.DataFrame) -> dict[str, float | int | None]:
    """Tính tổng tin nhắn, phân bố từng nhãn sentiment, độ tự tin và E2E latency TB."""
    total = int(len(df))
    if total == 0:
        return {
            "total": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "positive_pct": 0.0,
            "neutral_pct": 0.0,
            "negative_pct": 0.0,
            "avg_confidence": 0.0,
            "avg_e2e_ms": None,
        }

    counts = df["sentiment"].astype(str).str.lower().value_counts()
    pos = int(counts.get("positive", 0))
    neu = int(counts.get("neutral", 0))
    neg = int(counts.get("negative", 0))

    conf = pd.to_numeric(df.get("confidence"), errors="coerce").dropna()
    avg_conf = round(float(conf.mean()), 3) if not conf.empty else 0.0

    e2e = pd.to_numeric(df.get("e2e_latency_ms"), errors="coerce").dropna()
    avg_e2e = round(float(e2e.mean()), 1) if not e2e.empty else None

    return {
        "total": total,
        "positive": pos,
        "neutral": neu,
        "negative": neg,
        "positive_pct": round(pos / total * 100.0, 1),
        "neutral_pct": round(neu / total * 100.0, 1),
        "negative_pct": round(neg / total * 100.0, 1),
        "avg_confidence": avg_conf,
        "avg_e2e_ms": avg_e2e,
    }


def build_sentiment_timeseries(
    df: pd.DataFrame,
    freq: str = "1min",
    tz: str = DISPLAY_TZ,
) -> pd.DataFrame:
    """Nhóm số lượng tin nhắn theo khung thời gian và nhãn sentiment."""
    cols = ["time_bucket", "positive", "negative", "neutral", "total", "net_sentiment"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    event_ts = _pick_event_time(df)
    working = df.loc[event_ts.notna()].copy()
    if working.empty:
        return pd.DataFrame(columns=cols)

    working["time_bucket"] = event_ts.loc[working.index].dt.tz_convert(tz).dt.floor(freq)
    working["sentiment"] = working["sentiment"].astype(str).str.lower()
    grouped = working.groupby(["time_bucket", "sentiment"]).size().unstack(fill_value=0)
    for label in SENTIMENT_LABELS:
        if label not in grouped.columns:
            grouped[label] = 0

    grouped = grouped[list(SENTIMENT_LABELS)].sort_index()
    grouped["total"] = grouped[list(SENTIMENT_LABELS)].sum(axis=1)
    grouped["net_sentiment"] = (
        (grouped["positive"] - grouped["negative"]) / grouped["total"].replace(0, 1)
    ).round(3)
    return grouped.reset_index()[cols]


def _p95(series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return float("nan")
    return float(np.percentile(clean, 95))


def build_monitoring_timeseries(
    df: pd.DataFrame,
    freq: str = "30s",
    tz: str = DISPLAY_TZ,
) -> pd.DataFrame:
    """Tổng hợp throughput và độ trễ Kafka→Spark, Spark→DB, E2E theo bucket thời gian."""
    cols = [
        "time_bucket",
        "messages",
        "throughput_msg_s",
        "kafka_to_spark_mean_ms",
        "spark_to_db_mean_ms",
        "e2e_mean_ms",
        "e2e_p95_ms",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    event_ts = _pick_event_time(df)
    working = df.loc[event_ts.notna()].copy()
    if working.empty:
        return pd.DataFrame(columns=cols)

    bucket_seconds = max(1.0, float(pd.Timedelta(freq).total_seconds()))
    working["time_bucket"] = event_ts.loc[working.index].dt.tz_convert(tz).dt.floor(freq)

    grouped = (
        working.groupby("time_bucket", sort=True)
        .agg(
            messages=("message_id", "count"),
            kafka_to_spark_mean_ms=("kafka_to_spark_ms", "mean"),
            spark_to_db_mean_ms=("spark_to_db_ms", "mean"),
            e2e_mean_ms=("e2e_latency_ms", "mean"),
            e2e_p95_ms=("e2e_latency_ms", _p95),
        )
        .reset_index()
    )
    grouped["throughput_msg_s"] = (grouped["messages"] / bucket_seconds).round(2)
    for col_name in ("kafka_to_spark_mean_ms", "spark_to_db_mean_ms", "e2e_mean_ms", "e2e_p95_ms"):
        grouped[col_name] = grouped[col_name].round(2)
    return grouped[cols]


def summarize_monitoring(df: pd.DataFrame, bucket_freq: str = "30s") -> dict[str, Any]:
    """Tính các KPI vận hành tổng thể từ các cột timestamp trong PostgreSQL."""
    if df.empty:
        return {
            "total_messages": 0,
            "active_runs": 0,
            "mean_throughput_msg_s": 0.0,
            "peak_throughput_msg_s": 0.0,
            "mean_kafka_to_spark_ms": None,
            "mean_spark_to_db_ms": None,
            "mean_e2e_ms": None,
            "p95_e2e_ms": None,
            "p99_e2e_ms": None,
        }

    ts_df = build_monitoring_timeseries(df, freq=bucket_freq)
    mean_tp = round(float(ts_df["throughput_msg_s"].mean()), 2) if not ts_df.empty else 0.0
    peak_tp = round(float(ts_df["throughput_msg_s"].max()), 2) if not ts_df.empty else 0.0

    def _mean_opt(col_name: str) -> float | None:
        clean = pd.to_numeric(df.get(col_name), errors="coerce").dropna()
        return round(float(clean.mean()), 2) if not clean.empty else None

    def _pct_opt(col_name: str, q: float) -> float | None:
        clean = pd.to_numeric(df.get(col_name), errors="coerce").dropna().to_numpy(dtype=float)
        return round(float(np.percentile(clean, q)), 2) if clean.size > 0 else None

    runs = df["run_id"].fillna("").astype(str)
    active_runs = int(runs.loc[runs != ""].nunique())

    return {
        "total_messages": int(len(df)),
        "active_runs": active_runs,
        "mean_throughput_msg_s": mean_tp,
        "peak_throughput_msg_s": peak_tp,
        "mean_kafka_to_spark_ms": _mean_opt("kafka_to_spark_ms"),
        "mean_spark_to_db_ms": _mean_opt("spark_to_db_ms"),
        "mean_e2e_ms": _mean_opt("e2e_latency_ms"),
        "p95_e2e_ms": _pct_opt("e2e_latency_ms", 95),
        "p99_e2e_ms": _pct_opt("e2e_latency_ms", 99),
    }


def build_run_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng tổng hợp kết quả theo từng (run_id, model_name, model_version)."""
    cols = [
        "run_id",
        "model_name",
        "model_version",
        "messages",
        "domains",
        "duration_s",
        "throughput_msg_s",
        "kafka_to_spark_mean_ms",
        "spark_to_db_mean_ms",
        "e2e_mean_ms",
        "e2e_p95_ms",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    working = df.copy()
    working["run_id_display"] = working["run_id"].fillna("").astype(str).replace("", "(no run_id)")
    working["event_ts"] = _pick_event_time(working)

    rows: list[dict[str, Any]] = []
    for (run_key, model_name, model_version), group in working.groupby(
        ["run_id_display", "model_name", "model_version"], dropna=False
    ):
        valid_ts = group["event_ts"].dropna()
        span_s = (
            max(1.0, float((valid_ts.max() - valid_ts.min()).total_seconds()))
            if len(valid_ts) >= 2
            else 1.0
        )
        msg_count = int(len(group))
        domains = ", ".join(sorted(group["domain"].dropna().astype(str).unique().tolist()))

        def _gmean(col_name: str) -> float | None:
            s = pd.to_numeric(group[col_name], errors="coerce").dropna()
            return round(float(s.mean()), 2) if not s.empty else None

        p95_val = _p95(group["e2e_latency_ms"])
        rows.append({
            "run_id": run_key,
            "model_name": str(model_name or ""),
            "model_version": str(model_version or ""),
            "messages": msg_count,
            "domains": domains,
            "duration_s": round(span_s, 1),
            "throughput_msg_s": round(msg_count / span_s, 2),
            "kafka_to_spark_mean_ms": _gmean("kafka_to_spark_ms"),
            "spark_to_db_mean_ms": _gmean("spark_to_db_ms"),
            "e2e_mean_ms": _gmean("e2e_latency_ms"),
            "e2e_p95_ms": round(p95_val, 2) if np.isfinite(p95_val) else None,
        })

    return pd.DataFrame(rows, columns=cols).sort_values("messages", ascending=False).reset_index(drop=True)
