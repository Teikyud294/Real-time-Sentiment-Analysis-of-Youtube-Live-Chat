# EXP02-A — Load, Stress và System Capacity Benchmark

## Mục tiêu và thuật ngữ

EXP02-A tăng **offered rate** (tốc độ producer được yêu cầu) để đo **achieved throughput** của Spark và PostgreSQL, độ trễ, Kafka backlog, tài nguyên và thời gian drain sau khi dừng producer. Sustainable throughput cần throughput gần với đầu vào, backlog không tăng kéo dài, latency có thể kiểm soát và message được reconcile đầy đủ. Không suy capacity chỉ từ throughput cao nhất.

Campaign dùng dữ liệu chat lịch sử tại `data/raw/ytb_live_chat_Esport.jsonl`, `data/raw/ytb_live_chat_Football.jsonl`, `data/raw/ytb_live_chat_Music.jsonl`. Runner lấy mẫu cân bằng theo domain từ raw JSONL, không dùng clean training CSV. Workload metadata ghi số source ID duy nhất, replay instances, phân bố domain, seed và SHA256.

## Baseline và protocol

- Model LR: `ml09_final_lr_candidate`, artifact SHA256 `c9169fbb60cf6624c38a98493507476a323fa5c2e5fcd062416d0833d5609b84`.
- Input P1, output P4, replication 1; Spark `local[4]`, 4 CPU, RAM 4 GiB, driver 2 GiB; CPU inference, batch 128, 1 thread; trigger 1 s; DB batch 500.
- Pilot: warm-up 30 s, measurement 60 s. Official: warm-up 30 s, measurement 120 s, drain timeout 180 s, ba repetitions mỗi rate.
- Measurement cohort: phase `measurement`, Kafka acknowledged, `produced_at` nằm trong `[window_start, window_end)`. E2E lọc theo identity cohort và bao gồm completion trong drain. Late emissions nằm ngoài cohort và không bị xóa.
- Throughput chỉ tính trong measurement window; drain không cộng vào throughput.
- CPU% là Docker CPU%, không chuẩn hóa theo một core. Lag growth dùng toàn bộ time series lag trong window.

Frozen official rates là **10, 30, 50, 100, 200 msg/s**, theo randomized block order trong `output/experiments/load_testing/exp02a_v1/frozen_configuration.json`. Không freeze lại hoặc đổi protocol khi tiếp tục campaign này.

## Kiểm tra môi trường

Từ thư mục project, chạy:

```powershell
.\.venv\Scripts\python.exe -m experiments.load_testing --help
.\.venv\Scripts\python.exe -m experiments.load_testing check --campaign exp02a_v1
docker compose ps
docker system df
Get-PSDrive D
```

Trước benchmark, xác nhận Kafka và PostgreSQL healthy, artifact hash khớp, workload checksum khớp frozen metadata, đủ dung lượng Docker/ổ đĩa. Không chạy nhiều official runs cùng lúc.

## Tái lập một campaign mới

Các lệnh sau dùng cho campaign mới. Không dùng lại tên `exp02a_v1` để tạo benchmark khác.

### Pilot tuần tự

```powershell
.\.venv\Scripts\python.exe -m experiments.load_testing pilot --campaign exp02a_new --rate 10
.\.venv\Scripts\python.exe -m experiments.load_testing pilot --campaign exp02a_new --rate 30
.\.venv\Scripts\python.exe -m experiments.load_testing pilot --campaign exp02a_new --rate 50
.\.venv\Scripts\python.exe -m experiments.load_testing pilot --campaign exp02a_new --rate 100
.\.venv\Scripts\python.exe -m experiments.load_testing pilot --campaign exp02a_new --rate 200
```

Chỉ tiếp tục tăng rate khi producer đạt gần target, Spark/DB theo kịp, message reconcile đủ và không có resource/disk risk. Pilot 500 msg/s của `exp02a_v1` bị **producer-limited**: synchronous acknowledgement chỉ phát khoảng 239 msg/s khi target 500; không dùng làm bằng chứng Spark overload. Không chạy 1000 msg/s trong campaign này.

### Freeze và official runs

Chọn các pilot rate đạt tiêu chí trước khi freeze. Ví dụ cho campaign mới:

```powershell
.\.venv\Scripts\python.exe -m experiments.load_testing freeze --campaign exp02a_new --rates 10 30 50 100 200
```

Kiểm tra schedule/checksum trong `frozen_configuration.json`, sau đó chạy một slot hoặc toàn bộ randomized schedule:

```powershell
.\.venv\Scripts\python.exe -m experiments.load_testing run --campaign exp02a_new --rate 100 --repetition 1
.\.venv\Scripts\python.exe -m experiments.load_testing official --campaign exp02a_new
.\.venv\Scripts\python.exe -m experiments.load_testing analyze --campaign exp02a_new
```

`official` chạy tuần tự và bỏ qua slot đã có trong `comparison.csv`, kể cả slot incomplete/failed; nó không tự retry để thay kết quả. Lưu raw evidence trước khi quyết định chạy repetition mới trong campaign riêng. Không sửa status incomplete thành completed.

## Quan sát Kafka, Spark, PostgreSQL và tài nguyên

```powershell
docker compose ps
docker stats --no-stream
docker compose logs -f kafka postgres
docker ps --filter "name=spark-sentiment"
```

Spark UI thường ở `http://localhost:4040` khi container Spark đang chạy. Container Spark/database/producer của từng run được tạo và dọn bởi runner; raw stdout/stderr lưu trong `output/experiments/<run_id>/*.log`. PostgreSQL host port mặc định 5432, Kafka host port 9092.

## Đọc các metrics

- Producer actual rate = acknowledged message IDs có `produced_at` trong window / window seconds.
- Spark throughput = tổng output count của batch ghi nhận trong window / window seconds.
- DB throughput = inserted count có commit timestamp trong window / window seconds.
- Attainment = Spark throughput / acknowledged producer rate; đây không phải CPU efficiency.
- Spark micro-batch latency lấy `durationMs.triggerExecution` (ms/batch); batch size là `numInputRows`. Batch phải non-empty và nằm trọn trong measurement window. Boundary batches được đếm riêng; batch kéo dài không bị xóa khỏi raw data.
- Application batch duration lấy `batch_metrics.batch_duration_ms`, là metric khác với Spark triggerExecution.
- E2E = `db_commit_observed_at - produced_at`; lọc theo acknowledged measurement message identity, kể cả DB commit trong drain.
- Completeness = unique persisted instances / expected valid instances. `pending` chưa được xác nhận mất; `confirmed missing` chỉ tính từ reconciliation cuối.
- Lag growth là độ dốc OLS trên tổng lag theo timestamp trong measurement window. Đọc cùng lag peak/final, E2E và drain; một peak đơn lẻ không đủ để gọi overload.
- Mean ± SD trong `load_summary.csv` dùng completed repetitions và sample SD (`ddof=1`). Percentile pooled trên message khác mean của percentile run-level.

## Kết quả đã xác minh của exp02a_v1

- Official schedule: 14 completed, 0 failed, 1 incomplete. 10 msg/s rep3 có một attempt trước đó bị ngắt trong warm-up sau 96/300 ack; attempt này được ghi riêng trong benchmark metadata, raw evidence giữ nguyên. Slot rep3 sau đó hoàn tất với run ID mới.
- 200 msg/s rep2 vẫn incomplete: 23,995/24,000 measurement messages được phát trong window, 5 phát ngay sau window. Cả 30,000 instances của run cuối cùng đều persisted; không có missing, duplicate, unexpected output hay failed batch. Status vẫn incomplete do cohort boundary.
- 500 msg/s pilot producer-limited, không phải overload evidence.
- Highest verified stable offered load trong window 120 s là 200 msg/s, nhưng được xem là gần saturation: Spark throughput gần target, peak lag và E2E tail tăng; chỉ có 2 repetitions hợp lệ ở mức này. Đây không phải maximum sustainable throughput. Không có official overload rate để xác định saturation chính xác.
- 10–100 msg/s có ba repetitions hoàn tất mỗi rate, completeness đầy đủ, lag trend gần phẳng và drain kết thúc. 200 msg/s có hai repetitions hợp lệ; run incomplete bị loại khỏi thống kê repetition.
- Spark triggerExecution trung bình ở 200 msg/s xấp xỉ/vượt trigger 1 s; đây là dấu hiệu tải cao, nhưng chưa đủ để kết luận Spark là bottleneck gốc. Producer sync/ack limit đã được xác nhận ở pilot 500 msg/s.

## Notebook, bảng và figures

Mở `notebooks/exp02a_load_stress_testing.ipynb`, chọn campaign ở cell đầu và chạy **Restart Kernel and Run All**. Notebook đọc raw data, tính Pandas, đối chiếu comparison summary và tạo 8 figure trực tiếp. PNG 300 DPI được ghi vào:

```text
output/experiments/load_testing/<campaign>/figures/
```

Campaign `exp02a_v1` có `pilot.csv`, `comparison.csv`, `load_summary.csv`, `frozen_configuration.json`, `benchmark_metadata.json`; raw run metrics nằm tại `output/experiments/<run_id>`. Không có bảng CSV bổ sung trùng chức năng.

## Troubleshooting và reproduction checklist

1. Nếu Docker daemon dừng, khởi động lại Docker Desktop, xác nhận `docker info`, Kafka/PostgreSQL healthy rồi mới chạy slot kế tiếp.
2. Nếu producer không đạt target, kiểm tra `producer.log`, `producer_metrics.csv`, scheduling/ack timing. Phân loại producer-limited; không quy thấp throughput cho Spark.
3. Nếu cohort thiếu, phân biệt late boundary, pending và confirmed missing qua `producer_metrics.csv`, `latency_metrics.csv`, `reconciliation.csv`. Giữ nguyên run incomplete và raw metrics.
4. Trước campaign: hash artifact/workload, frozen order, resource/disk, Kafka/PostgreSQL health.
5. Sau mỗi run: status, cohort count, Spark/DB output, reconciliation, lag/drain và error logs.
6. Sau lịch: `analyze`, mở notebook và chạy từ kernel mới; kiểm tra các figure trong đúng campaign directory.

Không training lại model; không sửa artifact/preprocessing, production partition config, Docker Compose hoặc streaming pipeline trong EXP02-A.
