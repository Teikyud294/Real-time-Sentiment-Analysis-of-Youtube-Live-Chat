"""Dashboard Cảm xúc Realtime & Giám sát Hệ thống (PostgreSQL) cho YouTube Live Chat."""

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

from src.dashboard import db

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

QUERY_LIMIT_OPTIONS: tuple[int, ...] = (2000, 5000, 20000)


def _format_latest_time(df: pd.DataFrame) -> str:
    for col_name in ("db_written_at", "processed_at", "kafka_timestamp"):
        if col_name in df.columns:
            series = pd.to_datetime(df[col_name], utc=True, errors="coerce").dropna()
            if not series.empty:
                latest = series.max()
                if pd.notna(latest):
                    return latest.tz_convert(db.DISPLAY_TZ).strftime("%H:%M:%S %d/%m/%Y")
    return "N/A"


def _render_sentiment_tab(df: pd.DataFrame, *, bucket_freq: str, table_limit: int) -> None:
    if df.empty:
        st.warning("Chưa có tin nhắn phù hợp bộ lọc hiện tại trong PostgreSQL.")
        return

    stats = db.compute_sentiment_breakdown(df)
    models = sorted({str(m) for m in df["model_name"].dropna().tolist() if str(m).strip()})
    domains = sorted({str(d) for d in df["domain"].dropna().tolist() if str(d).strip()})
    latest_local = _format_latest_time(df)

    st.caption(
        f"Cập nhật gần nhất: **{latest_local}** (UTC+7) · Model: **{', '.join(models) or 'N/A'}** · "
        f"Domain: **{', '.join(domains) or 'N/A'}** · Đang hiển thị **{stats['total']:,}** tin nhắn"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tổng số tin nhắn", f"{stats['total']:,}")
    c2.metric("Positive", f"{stats['positive_pct']:.1f}%", f"{stats['positive']:,} tin")
    c3.metric("Neutral", f"{stats['neutral_pct']:.1f}%", f"{stats['neutral']:,} tin")
    c4.metric("Negative", f"{stats['negative_pct']:.1f}%", f"{stats['negative']:,} tin", delta_color="inverse")
    c5.metric(
        "E2E Latency TB",
        f"{stats['avg_e2e_ms']:.0f} ms" if stats["avg_e2e_ms"] is not None else "N/A",
        f"Conf TB: {stats['avg_confidence']:.2f}",
    )

    left_col, right_col = st.columns([1, 1.3])
    with left_col:
        st.subheader("Tỷ lệ Sentiment")
        pie_df = pd.DataFrame([
            {"Nhãn": SENTIMENT_DISPLAY[lbl], "Số lượng": stats[lbl]}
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
        group_col = "domain" if df["domain"].nunique() > 1 else "video_id"
        group_title = "Domain" if group_col == "domain" else "Video ID"
        st.subheader(f"Phân bố Sentiment theo {group_title}")
        grouped = df.groupby([group_col, "sentiment"]).size().reset_index(name="Số lượng")
        grouped["Nhãn"] = grouped["sentiment"].map(SENTIMENT_DISPLAY).fillna(grouped["sentiment"])
        fig_bar = px.bar(
            grouped,
            x=group_col,
            y="Số lượng",
            color="Nhãn",
            barmode="group",
            color_discrete_map={
                "Positive": SENTIMENT_COLORS["positive"],
                "Neutral": SENTIMENT_COLORS["neutral"],
                "Negative": SENTIMENT_COLORS["negative"],
            },
            labels={group_col: group_title},
        )
        fig_bar.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig_bar, width="stretch")

    st.subheader("Diễn biến Sentiment theo thời gian")
    ts_df = db.build_sentiment_timeseries(df, freq=bucket_freq)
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

    st.subheader(f"Tin nhắn gần nhất (tối đa {table_limit} dòng)")
    recent = df.head(table_limit).copy()
    event_ts = pd.to_datetime(recent["db_written_at"], utc=True, errors="coerce")
    recent["Thời gian"] = event_ts.dt.tz_convert(db.DISPLAY_TZ).dt.strftime("%H:%M:%S").fillna("N/A")
    recent["Nhãn"] = recent["sentiment"].map(SENTIMENT_DISPLAY).fillna(recent["sentiment"])

    display_cols = {
        "Thời gian": "Thời gian",
        "domain": "Domain",
        "video_id": "Video ID",
        "message": "Tin nhắn gốc",
        "clean_message": "Sau tiền xử lý",
        "Nhãn": "Sentiment",
        "confidence": "Độ tự tin",
        "model_name": "Model",
        "e2e_latency_ms": "E2E (ms)",
    }
    table_df = recent[list(display_cols.keys())].rename(columns=display_cols)
    table_df["Độ tự tin"] = pd.to_numeric(table_df["Độ tự tin"], errors="coerce").round(3)
    table_df["E2E (ms)"] = pd.to_numeric(table_df["E2E (ms)"], errors="coerce").round(1)

    st.dataframe(table_df, width="stretch", hide_index=True, height=380)
    st.download_button(
        label="Tải bảng tin nhắn đang lọc (.csv)",
        data=table_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"live_chat_sentiment_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def _render_monitoring_tab(df: pd.DataFrame, *, bucket_freq: str) -> None:
    if df.empty:
        st.info("Chưa có dữ liệu trong PostgreSQL để tính toán chỉ số giám sát.")
        return

    summary = db.summarize_monitoring(df, bucket_freq=bucket_freq)
    ts_df = db.build_monitoring_timeseries(df, freq=bucket_freq)
    runs_df = db.build_run_summary_table(df)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Tổng tin đã lưu DB", f"{summary['total_messages']:,}", f"{summary['active_runs']} run_id")
    m2.metric(
        "Throughput TB",
        f"{summary['mean_throughput_msg_s']:.2f} msg/s",
        f"Đỉnh: {summary['peak_throughput_msg_s']:.2f} msg/s",
    )
    m3.metric(
        "Kafka → Spark TB",
        f"{summary['mean_kafka_to_spark_ms']:.1f} ms" if summary["mean_kafka_to_spark_ms"] is not None else "N/A",
    )
    m4.metric(
        "Spark → DB TB",
        f"{summary['mean_spark_to_db_ms']:.1f} ms" if summary["mean_spark_to_db_ms"] is not None else "N/A",
    )
    m5.metric(
        "E2E Latency TB",
        f"{summary['mean_e2e_ms']:.1f} ms" if summary["mean_e2e_ms"] is not None else "N/A",
        f"P95: {summary['p95_e2e_ms']:.1f} ms" if summary["p95_e2e_ms"] is not None else "",
    )

    if not ts_df.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Lưu lượng & Throughput theo thời gian")
            fig_tp = go.Figure()
            fig_tp.add_trace(
                go.Bar(
                    x=ts_df["time_bucket"],
                    y=ts_df["messages"],
                    name="Số tin nhắn",
                    marker_color="#3b82f6",
                    opacity=0.65,
                )
            )
            fig_tp.add_trace(
                go.Scatter(
                    x=ts_df["time_bucket"],
                    y=ts_df["throughput_msg_s"],
                    name="Throughput (msg/s)",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="#0f766e", width=2.4),
                )
            )
            fig_tp.update_layout(
                xaxis_title="Thời gian (UTC+7)",
                yaxis=dict(title="Số tin nhắn / bucket"),
                yaxis2=dict(title="Throughput (msg/s)", overlaying="y", side="right"),
                hovermode="x unified",
                margin=dict(t=15, b=15, l=15, r=15),
                height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_tp, width="stretch")

        with col_b:
            st.subheader("Độ trễ các chặng: Kafka → Spark → DB → E2E (ms)")
            fig_lat = go.Figure()
            series_specs = [
                ("kafka_to_spark_mean_ms", "Kafka → Spark TB (ms)", "#f59e0b"),
                ("spark_to_db_mean_ms", "Spark → DB TB (ms)", "#2563eb"),
                ("e2e_mean_ms", "E2E TB (ms)", "#10b981"),
                ("e2e_p95_ms", "E2E P95 (ms)", "#dc2626"),
            ]
            for col_name, title, color in series_specs:
                if col_name in ts_df.columns and ts_df[col_name].notna().any():
                    fig_lat.add_trace(
                        go.Scatter(
                            x=ts_df["time_bucket"],
                            y=ts_df[col_name],
                            mode="lines+markers",
                            name=title,
                            line=dict(color=color, width=2),
                        )
                    )
            fig_lat.update_layout(
                xaxis_title="Thời gian (UTC+7)",
                yaxis_title="Độ trễ (ms)",
                hovermode="x unified",
                margin=dict(t=15, b=15, l=15, r=15),
                height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_lat, width="stretch")

    st.subheader("Tổng hợp theo Run ID & Model")
    st.dataframe(runs_df, width="stretch", hide_index=True, height=260)
    st.download_button(
        label="Xuất tổng hợp giám sát (.csv)",
        data=runs_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"postgres_monitoring_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="YouTube Live Chat Sentiment Dashboard",
        page_icon="📊",
        layout="wide",
    )

    cfg = db.PostgresConfig.from_env()

    st.title("📊 YouTube Live Chat — Real-Time Sentiment Dashboard")
    st.caption("Nguồn dữ liệu: PostgreSQL (`sentiment_predictions`) · Kafka → Spark Structured Streaming → PostgreSQL")

    conn_ok, conn_detail = db.check_connection(cfg)
    options = db.fetch_filter_options(cfg) if conn_ok else {
        "run_ids": [],
        "domains": list(db.VALID_DOMAINS),
        "video_ids": [],
        "model_names": [],
        "table_ready": False,
        "error": conn_detail,
    }

    with st.sidebar:
        st.header("Kết nối PostgreSQL")
        if conn_ok:
            st.success(conn_detail)
        else:
            st.error(conn_detail)

        col_btn, col_auto = st.columns([1, 1.2])
        if col_btn.button("Làm mới", width="stretch"):
            st.rerun()
        auto_refresh = col_auto.toggle("Auto-refresh", value=False)
        refresh_sec = st.slider(
            "Chu kỳ làm mới (giây)",
            min_value=3,
            max_value=30,
            value=min(30, max(3, cfg.refresh_seconds)),
            disabled=not auto_refresh,
        )

        st.divider()
        st.header("Bộ lọc hiển thị")

        run_choices = ["Tất cả", *options["run_ids"]]
        run_choice = st.selectbox("Run ID", options=run_choices, index=0)
        selected_run = None if run_choice == "Tất cả" else run_choice

        domain_options = options["domains"] or list(db.VALID_DOMAINS)
        selected_domains = st.multiselect(
            "Domain",
            options=domain_options,
            default=domain_options,
        )

        video_choices = ["Tất cả", *options["video_ids"]]
        video_choice = st.selectbox("Video ID", options=video_choices, index=0)
        selected_video = None if video_choice == "Tất cả" else video_choice

        selected_sentiments = st.multiselect(
            "Nhãn Sentiment",
            options=list(db.SENTIMENT_LABELS),
            default=list(db.SENTIMENT_LABELS),
            format_func=lambda x: SENTIMENT_DISPLAY[x],
        )

        window_label = st.selectbox("Khung thời gian", options=list(TIME_WINDOWS.keys()), index=4)
        bucket_label = st.selectbox("Độ phân giải biểu đồ", options=list(BUCKET_OPTIONS.keys()), index=1)
        keyword = st.text_input("Tìm kiếm từ khóa", placeholder="VD: vô địch, lag, 1S...")
        table_limit = st.slider("Số dòng tin nhắn gần nhất", min_value=20, max_value=300, value=50, step=10)
        query_limit = st.selectbox("Giới hạn truy vấn DB", options=list(QUERY_LIMIT_OPTIONS), index=1)

    if not conn_ok:
        st.info(
            "Dashboard chưa kết nối được tới PostgreSQL.\n\n"
            "Hãy kiểm tra Docker (`docker compose up -d kafka postgres`), file `.env`, và chạy "
            "`spark-sentiment` + `postgres-consumer` theo hướng dẫn trong `README.md`."
        )
        return

    if not options["table_ready"]:
        st.info(
            f"Đã kết nối PostgreSQL tại `{cfg.host}:{cfg.port}/{cfg.dbname}`, nhưng chưa có bảng "
            f"`{cfg.schema}.sentiment_predictions`.\n\n"
            "Hãy khởi động `postgres-consumer` (`docker compose --profile database up -d`) và đẩy tin nhắn từ Producer."
        )
        return

    run_every = timedelta(seconds=refresh_sec) if auto_refresh else None

    @st.fragment(run_every=run_every)
    def _live_body() -> None:
        df = db.fetch_predictions(
            cfg,
            run_id=selected_run,
            domains=selected_domains,
            video_id=selected_video,
            sentiments=selected_sentiments,
            window_minutes=TIME_WINDOWS[window_label],
            keyword=keyword,
            limit=query_limit,
        )
        bucket_freq = BUCKET_OPTIONS[bucket_label]

        tab_sentiment, tab_monitoring = st.tabs([
            "💬 Cảm xúc Realtime",
            "📈 Giám sát Hệ thống (Monitoring)",
        ])
        with tab_sentiment:
            _render_sentiment_tab(df, bucket_freq=bucket_freq, table_limit=table_limit)
        with tab_monitoring:
            _render_monitoring_tab(df, bucket_freq=bucket_freq)

    _live_body()


if __name__ == "__main__":
    main()
