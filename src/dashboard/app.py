"""Dashboard MVP (Phase 5) & Giám sát Streaming (Phase 6) cho YouTube Live Chat Sentiment."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from configs.setting import SENTIMENT_LABELS, load_settings
from src.dashboard.mock_data import append_mock_batch, generate_mock_dataset
from src.streaming.consumerMetrics import read_metrics, summarize_metrics
from src.streaming.sink import read_parquet_messages

DISPLAY_TZ = "Asia/Ho_Chi_Minh"

SENTIMENT_COLORS: dict[str, str] = {
    "positive": "#16a34a",
    "neutral": "#64748b",
    "negative": "#dc2626",
}

SENTIMENT_DISPLAY: dict[str, str] = {
    "positive": "Positive",
    "neutral": "Neutral",
    "negative": "Negative",
}

TIME_WINDOWS: dict[str, int | None] = {
    "5 phút gần nhất": 5,
    "15 phút gần nhất": 15,
    "30 phút gần nhất": 30,
    "1 giờ gần nhất": 60,
    "Toàn bộ thời gian": None,
}

BUCKET_OPTIONS: dict[str, str] = {
    "10 giây": "10s",
    "30 giây": "30s",
    "1 phút": "1min",
    "5 phút": "5min",
}


def compute_sentiment_breakdown(df: pd.DataFrame) -> dict[str, float | int | None]:
    """Tính tổng số tin nhắn, số lượng & tỷ lệ từng nhãn cảm xúc và độ trễ trung bình."""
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
            "avg_score": 0.0,
            "avg_e2e_ms": None,
        }

    counts = df["sentiment_label"].str.lower().value_counts()
    pos = int(counts.get("positive", 0))
    neu = int(counts.get("neutral", 0))
    neg = int(counts.get("negative", 0))

    avg_score = float(pd.to_numeric(df["sentiment_score"], errors="coerce").dropna().mean() or 0.0)
    e2e = pd.to_numeric(df["e2e_latency_ms"], errors="coerce").dropna()
    avg_e2e = round(float(e2e.mean()), 1) if not e2e.empty else None

    return {
        "total": total,
        "positive": pos,
        "neutral": neu,
        "negative": neg,
        "positive_pct": round(pos / total * 100.0, 1),
        "neutral_pct": round(neu / total * 100.0, 1),
        "negative_pct": round(neg / total * 100.0, 1),
        "avg_score": round(avg_score, 3),
        "avg_e2e_ms": avg_e2e,
    }


def build_sentiment_timeseries(df: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """Nhóm số lượng tin nhắn theo khung thời gian và nhãn sentiment."""
    if df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["time_bucket", *SENTIMENT_LABELS, "total", "net_sentiment"])

    working = df.dropna(subset=["timestamp"]).copy()
    if working.empty:
        return pd.DataFrame(columns=["time_bucket", *SENTIMENT_LABELS, "total", "net_sentiment"])

    working["time_bucket"] = working["timestamp"].dt.tz_convert(DISPLAY_TZ).dt.floor(freq)
    grouped = (
        working.groupby(["time_bucket", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
    )
    for label in SENTIMENT_LABELS:
        if label not in grouped.columns:
            grouped[label] = 0

    grouped = grouped[list(SENTIMENT_LABELS)].sort_index()
    grouped["total"] = grouped[list(SENTIMENT_LABELS)].sum(axis=1)
    grouped["net_sentiment"] = (
        (grouped["positive"] - grouped["negative"]) / grouped["total"].replace(0, 1)
    ).round(3)
    return grouped.reset_index()


def _render_sentiment_tab(
    parquet_path: Path,
    *,
    selected_video: str | None,
    selected_labels: list[str],
    window_minutes: int | None,
    bucket_freq: str,
    keyword: str,
    table_limit: int,
) -> None:
    df_all = read_parquet_messages(parquet_path)

    if df_all.empty:
        st.info(
            f"Chưa có dữ liệu Parquet tại `{parquet_path}`.\n\n"
            "Bạn có thể chạy Spark Streaming Consumer hoặc mở mục **Dữ liệu giả lập (Demo / Test)** "
            "ở thanh bên trái và nhấn **Tạo bộ dữ liệu mẫu** để kiểm thử ngay."
        )
        return

    filtered = df_all.copy()
    if selected_video:
        filtered = filtered.loc[filtered["video_id"] == selected_video]
    if selected_labels:
        allowed = {lbl.lower() for lbl in selected_labels}
        filtered = filtered.loc[filtered["sentiment_label"].str.lower().isin(allowed)]
    if window_minutes is not None and not filtered["timestamp"].dropna().empty:
        latest_ts = filtered["timestamp"].max()
        cutoff = latest_ts - timedelta(minutes=window_minutes)
        filtered = filtered.loc[filtered["timestamp"] >= cutoff]
    if keyword.strip():
        kw = keyword.strip()
        mask = filtered["message"].fillna("").str.contains(kw, case=False, regex=False) | filtered[
            "clean_message"
        ].fillna("").str.contains(kw, case=False, regex=False)
        filtered = filtered.loc[mask]

    if filtered.empty:
        st.warning("Không có tin nhắn nào khớp bộ lọc hiện tại. Hãy nới rộng khoảng thời gian hoặc từ khóa.")
        return

    stats = compute_sentiment_breakdown(filtered)
    models = sorted(filtered["model_name"].dropna().astype(str).unique().tolist())
    latest_local = filtered["timestamp"].max().tz_convert(DISPLAY_TZ).strftime("%H:%M:%S %d/%m/%Y")
    st.caption(
        f"Dữ liệu gần nhất: **{latest_local}** (UTC+7) · Model: **{', '.join(models) or 'N/A'}** · "
        f"Đang hiển thị **{stats['total']:,}** / {len(df_all):,} tin nhắn"
    )

    # 1. KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tổng số tin nhắn", f"{stats['total']:,}")
    c2.metric("Positive", f"{stats['positive_pct']:.1f}%", f"{stats['positive']:,} tin")
    c3.metric("Neutral", f"{stats['neutral_pct']:.1f}%", f"{stats['neutral']:,} tin")
    c4.metric("Negative", f"{stats['negative_pct']:.1f}%", f"{stats['negative']:,} tin", delta_color="inverse")
    c5.metric(
        "E2E Latency TB",
        f"{stats['avg_e2e_ms']:.0f} ms" if stats["avg_e2e_ms"] is not None else "N/A",
        f"Conf TB: {stats['avg_score']:.2f}",
    )

    # 2. Biểu đồ tỷ lệ sentiment & phân bố theo video
    left_col, right_col = st.columns([1, 1.3])
    with left_col:
        st.subheader("Tỷ lệ Sentiment")
        pie_df = pd.DataFrame([
            {"Nhãn": SENTIMENT_DISPLAY[lbl], "label_key": lbl, "Số lượng": stats[lbl]}
            for lbl in ("positive", "neutral", "negative")
        ])
        fig_pie = px.pie(
            pie_df,
            names="Nhãn",
            values="Số lượng",
            hole=0.48,
            color="Nhãn",
            color_discrete_map={
                "Positive": SENTIMENT_COLORS["positive"],
                "Neutral": SENTIMENT_COLORS["neutral"],
                "Negative": SENTIMENT_COLORS["negative"],
            },
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=True, height=320)
        st.plotly_chart(fig_pie, width="stretch")

    with right_col:
        st.subheader("Phân bố Sentiment theo Video")
        by_video = (
            filtered.groupby(["video_id", "sentiment_label"])
            .size()
            .reset_index(name="Số lượng")
        )
        by_video["Nhãn"] = by_video["sentiment_label"].map(SENTIMENT_DISPLAY)
        fig_bar = px.bar(
            by_video,
            x="video_id",
            y="Số lượng",
            color="Nhãn",
            barmode="group",
            color_discrete_map={
                "Positive": SENTIMENT_COLORS["positive"],
                "Neutral": SENTIMENT_COLORS["neutral"],
                "Negative": SENTIMENT_COLORS["negative"],
            },
            labels={"video_id": "Video ID"},
        )
        fig_bar.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig_bar, width="stretch")

    # 3. Biểu đồ cảm xúc theo thời gian
    st.subheader("Diễn biến Sentiment theo thời gian")
    ts_df = build_sentiment_timeseries(filtered, freq=bucket_freq)
    if not ts_df.empty:
        fig_ts = go.Figure()
        for label in ("positive", "neutral", "negative"):
            fig_ts.add_trace(
                go.Scatter(
                    x=ts_df["time_bucket"],
                    y=ts_df[label],
                    mode="lines+markers",
                    name=SENTIMENT_DISPLAY[label],
                    line=dict(color=SENTIMENT_COLORS[label], width=2.2),
                    stackgroup="one",
                )
            )
        fig_ts.update_layout(
            xaxis_title="Thời gian (UTC+7)",
            yaxis_title="Số tin nhắn / khung thời gian",
            hovermode="x unified",
            margin=dict(t=15, b=15, l=15, r=15),
            height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_ts, width="stretch")

    # 4. Bảng tin nhắn gần nhất
    st.subheader(f"Tin nhắn gần nhất (tối đa {table_limit} dòng)")
    recent = filtered.head(table_limit).copy()
    recent["Thời gian"] = recent["timestamp"].dt.tz_convert(DISPLAY_TZ).dt.strftime("%H:%M:%S")
    recent["Nhãn"] = recent["sentiment_label"].map(SENTIMENT_DISPLAY).fillna(recent["sentiment_label"])
    display_cols = {
        "Thời gian": "Thời gian",
        "video_id": "Video ID",
        "author": "Người gửi",
        "message": "Tin nhắn gốc",
        "clean_message": "Sau tiền xử lý",
        "Nhãn": "Sentiment",
        "sentiment_score": "Độ tự tin",
        "e2e_latency_ms": "E2E (ms)",
    }
    table_df = recent[list(display_cols.keys())].rename(columns=display_cols)
    table_df["Độ tự tin"] = table_df["Độ tự tin"].round(3)
    table_df["E2E (ms)"] = table_df["E2E (ms)"].round(1)

    st.dataframe(table_df, width="stretch", hide_index=True, height=380)
    st.download_button(
        label="Tải bảng tin nhắn đang lọc (.csv)",
        data=table_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"live_chat_sentiment_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def _render_monitoring_tab(metrics_dir: Path) -> None:
    metrics_df = read_metrics(metrics_dir)
    if metrics_df.empty:
        st.info(
            f"Chưa có dữ liệu monitoring tại `{metrics_dir}`.\n\n"
            "Chạy `ConsumerMetricsLogger` trong Spark Streaming hoặc nhấn **Tạo bộ dữ liệu mẫu** "
            "ở thanh bên trái để xem biểu đồ hiệu năng."
        )
        return

    run_ids = sorted(metrics_df["run_id"].dropna().astype(str).unique().tolist())
    selected_run = st.selectbox("Chọn Run ID", options=["Tất cả", *run_ids], index=0)
    view_df = metrics_df if selected_run == "Tất cả" else metrics_df.loc[metrics_df["run_id"] == selected_run]
    summary = summarize_metrics(view_df)

    # KPI vận hành
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Tổng Micro-batch", f"{summary['batches']:,}", f"{summary['total_messages']:,} tin")
    m2.metric(
        "Throughput TB",
        f"{summary['mean_throughput_msg_s']:.1f} msg/s",
        f"Đỉnh: {summary['peak_throughput_msg_s']:.1f} msg/s",
    )
    m3.metric(
        "Tỷ lệ tin lỗi",
        f"{summary['error_rate_pct']:.2f}%",
        f"{summary['invalid_messages']:,} lỗi",
        delta_color="inverse",
    )
    m4.metric(
        "Spark Latency TB",
        f"{summary['mean_spark_processing_ms']:.1f} ms",
        f"P95: {summary['p95_spark_processing_ms']:.1f} ms",
    )
    m5.metric(
        "E2E Latency TB",
        f"{summary['mean_e2e_latency_ms']:.1f} ms" if summary["mean_e2e_latency_ms"] is not None else "N/A",
        f"P95: {summary['p95_e2e_latency_ms']:.1f} ms" if summary["p95_e2e_latency_ms"] is not None else "",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Throughput & Tin hợp lệ / lỗi theo Batch")
        fig_tp = go.Figure()
        fig_tp.add_trace(
            go.Bar(x=view_df["batch_id"], y=view_df["valid_count"], name="Hợp lệ", marker_color="#3b82f6", opacity=0.65)
        )
        fig_tp.add_trace(
            go.Bar(x=view_df["batch_id"], y=view_df["invalid_count"], name="Lỗi", marker_color="#ef4444", opacity=0.8)
        )
        fig_tp.add_trace(
            go.Scatter(
                x=view_df["batch_id"],
                y=view_df["throughput_msg_s"],
                name="Throughput (msg/s)",
                mode="lines+markers",
                yaxis="y2",
                line=dict(color="#0f766e", width=2.4),
            )
        )
        fig_tp.update_layout(
            barmode="stack",
            xaxis_title="Batch ID",
            yaxis=dict(title="Số tin nhắn"),
            yaxis2=dict(title="Throughput (msg/s)", overlaying="y", side="right"),
            hovermode="x unified",
            margin=dict(t=15, b=15, l=15, r=15),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tp, width="stretch")

    with col_b:
        st.subheader("Độ trễ xử lý: Kafka / Spark / End-to-End (ms)")
        fig_lat = go.Figure()
        series_specs = [
            ("kafka_latency_mean_ms", "Kafka TB (ms)", "#f59e0b"),
            ("spark_processing_ms", "Spark Batch (ms)", "#2563eb"),
            ("e2e_latency_mean_ms", "E2E TB (ms)", "#10b981"),
            ("e2e_latency_p95_ms", "E2E P95 (ms)", "#dc2626"),
        ]
        for col_name, title, color in series_specs:
            if col_name in view_df.columns and view_df[col_name].notna().any():
                fig_lat.add_trace(
                    go.Scatter(
                        x=view_df["batch_id"],
                        y=view_df[col_name],
                        mode="lines+markers",
                        name=title,
                        line=dict(color=color, width=2),
                    )
                )
        fig_lat.update_layout(
            xaxis_title="Batch ID",
            yaxis_title="Độ trễ (ms)",
            hovermode="x unified",
            margin=dict(t=15, b=15, l=15, r=15),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_lat, width="stretch")

    st.subheader("Log chi tiết từng Micro-batch")
    log_df = view_df.sort_values(["recorded_at", "batch_id"], ascending=[False, False]).copy()
    if "recorded_at" in log_df.columns:
        log_df["recorded_at"] = log_df["recorded_at"].dt.tz_convert(DISPLAY_TZ).dt.strftime("%Y-%m-%d %H:%M:%S")
    st.dataframe(log_df, width="stretch", hide_index=True, height=300)
    st.download_button(
        label="Xuất metrics phục vụ báo cáo Phase 7 (.csv)",
        data=log_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"consumer_metrics_export_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="YouTube Live Chat Sentiment Dashboard",
        page_icon="📊",
        layout="wide",
    )

    settings = load_settings()

    st.title("📊 YouTube Live Chat — Real-Time Sentiment Dashboard")
    st.caption("Tầng lưu trữ: Apache Parquet (Hive-partitioned) · Spark Structured Streaming & Monitoring")

    with st.sidebar:
        st.header("Cấu hình nguồn dữ liệu")
        parquet_input = st.text_input("Thư mục Parquet", value=str(settings.output_parquet_path))
        metrics_input = st.text_input("Thư mục Metrics", value=str(settings.metrics_dir))
        parquet_path = Path(parquet_input)
        metrics_path = Path(metrics_input)

        col_btn, col_auto = st.columns([1, 1.2])
        if col_btn.button("Làm mới", width="stretch"):
            st.rerun()
        auto_refresh = col_auto.toggle("Auto-refresh", value=False)
        refresh_sec = st.slider(
            "Chu kỳ làm mới (giây)",
            min_value=3,
            max_value=30,
            value=min(30, max(3, settings.dashboard_refresh_seconds)),
            disabled=not auto_refresh,
        )

        st.divider()
        st.header("Bộ lọc hiển thị")
        preview_df = read_parquet_messages(parquet_path)
        video_options = ["Tất cả"] + (
            sorted(preview_df["video_id"].dropna().astype(str).unique().tolist())
            if not preview_df.empty
            else []
        )
        video_choice = st.selectbox("Video ID", options=video_options, index=0)
        selected_video = None if video_choice == "Tất cả" else video_choice

        selected_labels = st.multiselect(
            "Nhãn Sentiment",
            options=list(SENTIMENT_LABELS),
            default=list(SENTIMENT_LABELS),
            format_func=lambda x: SENTIMENT_DISPLAY[x],
        )
        window_label = st.selectbox("Khung thời gian", options=list(TIME_WINDOWS.keys()), index=4)
        bucket_label = st.selectbox("Độ phân giải biểu đồ", options=list(BUCKET_OPTIONS.keys()), index=2)
        keyword = st.text_input("Tìm kiếm từ khóa", placeholder="VD: vô địch, lag, 1S...")
        table_limit = st.slider("Số dòng tin nhắn gần nhất", min_value=20, max_value=300, value=50, step=10)

        st.divider()
        with st.expander("Dữ liệu giả lập (Demo / Test)", expanded=preview_df.empty):
            st.write("Dùng để kiểm thử Dashboard độc lập trước khi nối Kafka/Spark.")
            if st.button("Tạo bộ dữ liệu mẫu (600 tin)", width="stretch"):
                res = generate_mock_dataset(
                    parquet_path,
                    metrics_path,
                    num_batches=20,
                    messages_per_batch=30,
                    reset=True,
                )
                st.success(f"Đã tạo {res['messages']} tin ({res['batches']} batches).")
                st.rerun()
            if st.button("Thêm 1 micro-batch (+30 tin)", width="stretch"):
                res = append_mock_batch(parquet_path, metrics_path, batch_size=30)
                st.success(f"Đã thêm batch #{res['batch_id']} (+{res['messages']} tin).")
                st.rerun()

    run_every = timedelta(seconds=refresh_sec) if auto_refresh else None

    @st.fragment(run_every=run_every)
    def _live_body() -> None:
        tab_sentiment, tab_monitoring = st.tabs([
            "💬 Cảm xúc Realtime (MVP)",
            "📈 Giám sát Hệ thống (Monitoring)",
        ])
        with tab_sentiment:
            _render_sentiment_tab(
                parquet_path,
                selected_video=selected_video,
                selected_labels=selected_labels,
                window_minutes=TIME_WINDOWS[window_label],
                bucket_freq=BUCKET_OPTIONS[bucket_label],
                keyword=keyword,
                table_limit=table_limit,
            )
        with tab_monitoring:
            _render_monitoring_tab(metrics_path)

    _live_body()


if __name__ == "__main__":
    main()
