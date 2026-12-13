# Real-time-Sentiment-Analysis-of-Youtube-Live-Chat
IE212 Final Project — Hệ thống phân tích cảm xúc bình luận YouTube Live Chat theo thời gian thực với **Kafka → Spark Structured Streaming (TF-IDF + Logistic Regression) → Kafka → PostgreSQL → Streamlit Dashboard**.

## 1. Yêu cầu môi trường (Prerequisites)
- **Python**: **3.11** (tương thích tốt nhất với PySpark 3.5.6 và NumPy 1.26).
- **Java**: Java 17 (nếu chạy Spark ngoài Docker).
- **Docker Desktop**: Đang bật (Linux containers / WSL2) để chạy Kafka, PostgreSQL, Spark Streaming và PostgreSQL Consumer.

## 2. Cài đặt môi trường Python & cấu hình `.env`

```powershell
# 1. Tạo môi trường ảo với Python 3.11
py -3.11 -m venv .venv

# 2. Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Tạo file .env từ mẫu
Copy-Item .env.example .env
```

## 3. Chạy Demo End-to-End (Kafka + Spark + PostgreSQL + Dashboard)

> Hướng dẫn chi tiết, 3 kịch bản trình bày (CSV Replay / YouTube VOD Replay / YouTube Live) và cách reset dữ liệu xem tại [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md).

### Bước 1: Build image Spark và khởi động Kafka + PostgreSQL

```powershell
docker build -f docker/spark.Dockerfile -t ytblc-spark-ml:3.5.6-v1 docker
docker compose --profile dev up -d kafka postgres kafka-ui
```

Đợi Kafka & PostgreSQL chuyển sang trạng thái `healthy` (`docker compose ps`).

### Bước 2: Tạo Kafka topics bắt buộc

`docker-compose.yml` tắt `KAFKA_AUTO_CREATE_TOPICS_ENABLE`, nên cần tạo sẵn 2 topic:

```powershell
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic youtube-live-chat --partitions 4 --replication-factor 1
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic youtube-live-chat-sentiment --partitions 4 --replication-factor 1
```

### Bước 3: Khởi động Spark Streaming và PostgreSQL Consumer

```powershell
docker compose --profile streaming --profile database up -d --build
```

- Spark UI: http://localhost:4040
- Kafka UI: http://localhost:8080

### Bước 4: Đẩy dữ liệu vào Kafka (chọn 1 trong 2 chế độ)

- **Chế độ Replay từ dữ liệu có sẵn (khuyên dùng khi demo):**

```powershell
.\.venv\Scripts\python.exe -m src.ingestion.replay_producer --rate 10 --limit 300
# Hoặc lặp liên tục để xem dashboard nhảy realtime cho đến khi nhấn Ctrl+C:
.\.venv\Scripts\python.exe -m src.ingestion.replay_producer --rate 10 --loop
```

- **Chế độ Live YouTube thật (livestream đang phát hoặc VOD có Live Chat Replay):**

```powershell
.\.venv\Scripts\python.exe -m src.ingestion.online_producer --video-id <YOUTUBE_VIDEO_ID> --domain esports
# Với VOD cũ có đoạn chờ dài ở đầu (VD: aFQnJc-TyNo), tua tới giây 2100 và dùng --fast nếu muốn đẩy nhanh:
.\.venv\Scripts\python.exe -m src.ingestion.online_producer --video-id aFQnJc-TyNo --domain esports --seektime 2100
```

> `domain` bắt buộc thuộc một trong ba giá trị: `esports`, `football`, `music`.

### Bước 5: Mở Streamlit Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

Trên thanh bên trái, bật **Auto-refresh** để xem **Tab Cảm xúc Realtime** và **Tab Giám sát Hệ thống** tự cập nhật từ PostgreSQL (`sentiment_predictions`).

## 4. Dừng hệ thống & Xử lý sự cố nhanh

```powershell
# Dừng toàn bộ container (giữ lại volume dữ liệu)
docker compose --profile dev --profile streaming --profile database down

# Dừng và xóa sạch dữ liệu Kafka/PostgreSQL (khi cần demo lại từ đầu)
docker compose --profile dev --profile streaming --profile database down -v
```

- **Dashboard báo chưa có bảng `sentiment_predictions`**: Kiểm tra `docker compose logs postgres-consumer` (consumer tự chạy `sql/init.sql` khi khởi động).
- **Spark không nhận tin từ `online_producer` / `replay_producer`**: Kiểm tra tên topic là `youtube-live-chat`, `domain` hợp lệ (`esports`/`football`/`music`) và `docker compose logs spark-sentiment`.
- **Chạy kiểm thử tự động**:

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_dashboard_postgres.py tests/test_demo_producers.py tests/test_database.py
```
