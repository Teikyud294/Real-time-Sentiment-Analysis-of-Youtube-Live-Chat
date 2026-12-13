# Hướng dẫn chạy Demo End-to-End

Tài liệu hướng dẫn từng bước dựng hệ thống và trình bày demo phân tích cảm xúc bình luận YouTube Live Chat theo thời gian thực.

---

## 1. Luồng kiến trúc tổng thể

```text
Producer (Replay CSV/JSONL hoặc YouTube Live / VOD Replay)
  └─> Kafka topic: youtube-live-chat (4 partitions)
        └─> Spark Structured Streaming (tiền xử lý + model TF-IDF LR)
              └─> Kafka topic: youtube-live-chat-sentiment (4 partitions)
                    └─> PostgreSQL Consumer (commit DB trước, offset sau)
                          └─> PostgreSQL: bảng sentiment_predictions
                                └─> Streamlit Dashboard (Realtime + Monitoring)
```

---

## 2. Chuẩn bị môi trường (chỉ làm lần đầu)

1. Bật **Docker Desktop** (chế độ Linux containers / WSL2) và chờ biểu tượng Docker sẵn sàng.
2. Tại thư mục gốc repo, tạo môi trường Python 3.11 và file `.env`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

> Lưu ý: `.env.example` đã cấu hình sẵn `POSTGRES_HOST=127.0.0.1` và `KAFKA_BOOTSTRAP_SERVERS=127.0.0.1:9092` để tránh lỗi chậm IPv6 (`localhost` → `::1`) trên Windows.

3. Build Docker image cho Spark Streaming (mất vài phút ở lần đầu):

```powershell
docker build -f docker/spark.Dockerfile -t ytblc-spark-ml:3.5.6-v1 docker
```

---

## 3. Khởi động toàn bộ dịch vụ trước khi Demo

### Bước 1: Bật Kafka, PostgreSQL và Kafka UI

```powershell
docker compose --profile dev up -d kafka postgres kafka-ui
docker compose ps
```

Đợi đến khi `ytblc-kafka` và `ytblc-postgres` hiển thị trạng thái `(healthy)`.

### Bước 2: Tạo 2 Kafka topics bắt buộc

`docker-compose.yml` tắt tự động tạo topic (`KAFKA_AUTO_CREATE_TOPICS_ENABLE=false`), nên cần tạo sẵn (an toàn khi chạy lại nhờ `--if-not-exists`):

```powershell
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic youtube-live-chat --partitions 4 --replication-factor 1
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic youtube-live-chat-sentiment --partitions 4 --replication-factor 1
```

### Bước 3: Bật Spark Streaming và PostgreSQL Consumer

```powershell
docker compose --profile streaming --profile database up -d --build
```

Kiểm tra log để chắc chắn 2 service đã sẵn sàng:

```powershell
docker compose --profile streaming logs --tail=20 spark-sentiment
docker compose --profile database logs --tail=20 postgres-consumer
```

Các giao diện web theo dõi phụ trợ:
- **Spark Web UI:** http://localhost:4040
- **Kafka UI:** http://localhost:8080

### Bước 4: Mở Streamlit Dashboard (Terminal 1)

```powershell
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

Trên thanh bên trái của Dashboard:
- Kiểm tra trạng thái **Kết nối OK (127.0.0.1:5432/ytblc · ...)** màu xanh.
- Bật **Auto-refresh** (mặc định 5 giây) trước khi chạy Producer ở Bước 5.

---

## 4. Ba kịch bản chạy Producer để Demo (Terminal 2)

### Kịch bản A — Replay dữ liệu mẫu có sẵn (ổn định nhất khi thuyết trình)

Đọc từ `data/splits/in-domain/test.csv` (đủ 3 domain `esports`, `football`, `music`), không phụ thuộc mạng YouTube:

```powershell
# Đẩy 300 tin với tốc độ 10 msg/s
.\.venv\Scripts\python.exe -m src.ingestion.replay_producer --rate 10 --limit 300 --run-id demo-csv

# Hoặc lặp liên tục trong suốt lúc thuyết trình (nhấn Ctrl+C để dừng):
.\.venv\Scripts\python.exe -m src.ingestion.replay_producer --rate 10 --loop --run-id demo-loop
```

Có thể lọc riêng 1 domain hoặc phát lại file `.jsonl` thô:

```powershell
.\.venv\Scripts\python.exe -m src.ingestion.replay_producer --domain esports --rate 15 --limit 200 --run-id demo-esports
.\.venv\Scripts\python.exe -m src.ingestion.replay_producer --input data/raw/<ten_file>.jsonl --domain esports --rate 10
```

### Kịch bản B — Replay trực tiếp từ VOD YouTube cũ (có Live Chat Replay)

Ví dụ với trận Chung kết Liên Quân Mobile `https://www.youtube.com/watch?v=aFQnJc-TyNo` (kênh Garena có bật *Top chat replay*). Vì ~25 phút đầu video là màn hình chờ đếm ngược, dùng `--seektime 2100` (tức phút 35) để tua thẳng vào lúc chat sôi nổi:

```powershell
# Phát theo nhịp thời gian thực của buổi live cũ:
.\.venv\Scripts\python.exe -m src.ingestion.online_producer --video-id aFQnJc-TyNo --domain esports --seektime 2100 --run-id demo-vod

# Hoặc thêm --fast để đẩy nhanh không chờ khoảng lặng:
.\.venv\Scripts\python.exe -m src.ingestion.online_producer --video-id aFQnJc-TyNo --domain esports --seektime 2100 --fast --run-id demo-vod-fast
```

### Kịch bản C — Kéo chat trực tiếp từ Livestream YouTube đang phát

```powershell
.\.venv\Scripts\python.exe -m src.ingestion.online_producer --video-id <YOUTUBE_VIDEO_ID> --domain esports --run-id demo-live
```

> Lưu ý: `--domain` bắt buộc thuộc một trong ba giá trị `esports`, `football`, `music` để Spark dùng đúng bộ từ điển chuẩn hóa.

---

## 5. Checklist trình bày trên Dashboard & Giao diện phụ

1. **Tab `💬 Cảm xúc Realtime`:**
   - Quan sát 5 KPI chính: Tổng số tin nhắn, tỷ lệ `Positive / Neutral / Negative`, `E2E Latency TB` và `Confidence TB`.
   - Biểu đồ Donut tỷ lệ sentiment, biểu đồ cột phân bố theo `Domain` / `Video ID`, biểu đồ diễn biến theo thời gian (`UTC+7`).
   - Bảng tin nhắn gần nhất cho thấy đồng thời **Tin nhắn gốc** và **Sau tiền xử lý** (nhờ bộ chuẩn hóa từ điển/teencode/entity), nhãn dự đoán và độ tự tin.
   - Thử bộ lọc `Run ID`, `Domain`, `Nhãn Sentiment`, `Tìm kiếm từ khóa` trên sidebar và nút **Làm mới**.
2. **Tab `📈 Giám sát Hệ thống (Monitoring)`:**
   - Trình bày các chỉ số đo trực tiếp từ PostgreSQL: `Throughput TB / Đỉnh (msg/s)`, độ trễ từng chặng `Kafka → Spark TB`, `Spark → DB TB`, `E2E TB & P95`, và bảng tổng hợp từng `Run ID`.
3. **Spark UI (`:4040`) & Kafka UI (`:8080`):**
   - Mở tab **Structured Streaming** trên Spark UI để minh họa micro-batch trigger `1 second` đang chạy thực tế.

---

## 6. Kiểm tra nhanh DB, dọn dữ liệu giữa các lần Demo & Xử lý lỗi

### Kiểm tra số dòng trong PostgreSQL

```powershell
docker exec ytblc-postgres psql -U ytblc -d ytblc -c "SELECT run_id, domain, sentiment, COUNT(*) FROM sentiment_predictions GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;"
```

### Xóa dữ liệu cũ để Demo lại từ đầu (giữ nguyên container & bảng)

```powershell
docker exec ytblc-postgres psql -U ytblc -d ytblc -c "TRUNCATE TABLE sentiment_predictions RESTART IDENTITY;"
```

### Dừng hệ thống sau khi Demo

```powershell
# Dừng toàn bộ container (giữ lại volume dữ liệu)
docker compose --profile dev --profile streaming --profile database down

# Hoặc dừng và xóa sạch volume Kafka + PostgreSQL
docker compose --profile dev --profile streaming --profile database down -v
```

### Khắc phục sự cố thường gặp

| Hiện tượng | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| Dashboard báo chưa có bảng `sentiment_predictions` | `postgres-consumer` chưa chạy hoặc chưa kết nối xong Postgres. Chạy `docker compose --profile database logs --tail=30 postgres-consumer`. |
| Producer chạy nhưng Postgres không có dòng mới | Kiểm tra 2 topic đã được tạo ở Bước 2 chưa; xem log `docker compose --profile streaming logs --tail=30 spark-sentiment`. |
| YouTube VOD vừa chạy lên không thấy tin nhắn mới | Đoạn đầu VOD ít chat — thêm `--seektime <giây>` (VD: `2100`) và `--fast` cho `online_producer.py`. |
| `docker compose up` báo thiếu biến môi trường | Chưa tạo `.env` từ `.env.example` (`Copy-Item .env.example .env`). |
