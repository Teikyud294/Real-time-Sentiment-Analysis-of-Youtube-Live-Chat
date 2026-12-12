# Hướng dẫn thực hiện EXP03 — Streaming Model Benchmark

> **Provenance:** `output/experiments/model_streaming_benchmark` chứa 15 official runs của Phase 3.9 cũ. Các lệnh benchmark bên dưới nếu không truyền `--campaign` sẽ dùng thư mục legacy này. Để tạo thí nghiệm mới mà không trộn hoặc ghi đè dữ liệu cũ, luôn đặt tên campaign mới theo mục H.

Tài liệu này hướng dẫn chuẩn bị, chạy pilot/official, theo dõi hệ thống và phân tích kết quả EXP03 trên Windows + Docker Desktop/WSL2. Benchmark dùng Kafka → Spark Structured Streaming → PostgreSQL trong môi trường container single-node; Phase 3.8 là kiểm tra concurrent end-to-end, còn Phase 3.9 đo riêng từng model với cùng workload/configuration. Kết quả EXP03 hỗ trợ nghiên cứu, không tự chọn model triển khai cuối cùng.

## A. Các chỉ số và vị trí đo

```text
Replay producer ──Kafka input──> Spark ──Kafka output──> PostgreSQL consumer ──> PostgreSQL
      │ acknowledgements          │ progress/batches       │ commits
      └────────────── latency event-to-database-commit ────────────────────────┘
```

- **Throughput**: số message/giây trong measurement window. Producer acknowledgment, Spark output và DB unique commit có mẫu số riêng.
- **Spark batch latency**: `durationMs.triggerExecution` trong `spark_progress.jsonl`, đơn vị ms/batch. Thống kê chính lấy batch không rỗng, thành công, bắt đầu và kết thúc trọn trong measurement window. Batch chạm biên được đếm riêng; `start_cohort` là phân tích phụ.
- **Application batch duration**: `batch_duration_ms` trong `batch_metrics.csv`, thời gian xử lý batch tại ứng dụng Spark. Không đồng nghĩa `triggerExecution`.
- **Inference latency**: riêng phần suy luận nếu `stage_metrics.csv` có dữ liệu. Không suy ra khi instrumentation không ghi mẫu.
- **E2E latency**: từ producer event đến database commit, `latency_metrics.csv`, đơn vị ms/message.
- **Kafka lag**: log-end offset trừ offset Spark đã xử lý hoặc DB consumer đã commit; lag cuối bằng 0 không có nghĩa backlog không từng tăng.
- **Amortized Spark cost**: batch wall time chia số output; không phải latency từng message.
- CPU là Docker CPU% chưa chuẩn hóa (có thể >100%), RAM là MiB. Online F1 không có vì replay không có nhãn sentiment ground truth.

## B. Baseline và phạm vi

Baseline hiện tại: LR, NB, RF, PhoBERT, ViSoBERT; CPU; offered rate 30 msg/s; 4 Kafka partitions; Spark `local[1]`; Spark limit 4 CPU/4 GiB, driver 2 GiB; inference thread 1; trigger 1 giây; batch inference 128; DB batch 500; warm-up 30 giây; đo 120 giây; drain tối đa 180 giây; 3 repetitions/model; workload raw 4.500 message (1.500/domain) với seed 42.

`local[1]` giữ số Spark task chạy đồng thời ổn định giữa model. Container được cấp 4 CPU để runtime/infrastructure hoạt động nhưng inference giới hạn một thread, giảm ảnh hưởng cạnh tranh CPU. Bốn Kafka partitions tạo cùng một topology cho mọi run, dù baseline single-node không khẳng định phân tán nhiều node. Trigger interval là chu kỳ kiểm tra micro-batch; batch size 128 giới hạn nhóm inference. Warm-up cho model/JVM/cache khởi tạo trước phép đo; drain cho backlog xử lý sau khi producer dừng. Offered rate 30 msg/s là tải cố định để so khả năng theo kịp, không phải mức tối ưu hóa từng model.

Thông số host đã ghi nhận khi chuẩn bị benchmark: Windows, Docker Desktop/WSL2; Docker báo 12 logical CPUs và khoảng 9.71 GiB RAM khả dụng; Kafka 4.3.1, PostgreSQL 19.0, Spark 3.5.6, Scala 2.12.18, Java 17, PyTorch CPU. Kafka limit 2 CPU/1536 MiB và PostgreSQL 1 CPU/1024 MiB. Hãy đọc `benchmark_metadata.json` và metadata từng run để xác nhận runtime image IDs, artifact checksums và dependency versions đang dùng; không pull image hay nâng dependency chỉ để chạy lại.

## C. Chuẩn bị trên Windows PowerShell

Chạy từ project root. Dùng virtualenv hiện có; nếu chưa có, tạo/cài dependencies theo setup của project (`requirements.txt`).

```powershell
Set-Location D:\TEIKYUD\YTB_LIVE_SENTIMENT
.\.venv\Scripts\Activate.ps1
docker version
docker compose ps
docker info --format 'Docker CPUs={{.NCPU}} MemoryBytes={{.MemTotal}}'
```

Khởi động đúng hai dịch vụ nền, kiểm tra broker và PostgreSQL:

```powershell
docker compose up -d kafka postgres
docker compose ps kafka postgres
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list
docker exec ytblc-postgres pg_isready
```

Kiểm tra cấu hình, artifacts, workload/checksum và frozen config:

```powershell
python -m json.tool models/deployment/manifest.json
python -m json.tool output/experiments/model_streaming_benchmark/frozen_configuration.json
Get-FileHash output/experiments/model_streaming_benchmark/raw_workload.jsonl -Algorithm SHA256
Get-Content output/experiments/model_streaming_benchmark/workload_metadata.json
python -m experiments.model_streaming_benchmark --help
```

SHA256 phải trùng `workload_metadata.json` và frozen configuration. Runner từ chối workload đã bị thay đổi. Kiểm tra đủ artifacts/model theo `models/deployment/manifest.json`; không chỉnh artifact, preprocessing hay cấu hình giữa các repetition.

## D. Chạy pilot và đóng băng cấu hình

Pilot dùng cửa sổ đo ngắn để kiểm tra readiness, model/preprocessing worker cache, throughput, lag, resource và drain. Có thể chạy pilot cả năm model:

```powershell
python -m experiments.model_streaming_benchmark pilot
```

Chờ lệnh kết thúc. Xem `pilot.csv` và `pilot_metadata.json` trong thư mục campaign; một model chỉ đủ điều kiện khi status completed, worker cache không reload bất thường, có metrics cần thiết và không có lỗi nghiêm trọng. `pilot` không có `--model` chạy cả năm model; thêm `--model lr` để chạy riêng LR.

Sau khi pilot của cả năm model completed, lưu configuration/artifact versions/workload checksum để cho manual repetitions:

```powershell
python -m experiments.model_streaming_benchmark freeze
```

Lệnh kiểm tra pilot và tạo `frozen_configuration.json`, không khởi chạy benchmark. Full official run cũng đóng băng cấu hình trước khi chạy.

## E. Official repetitions và tiếp tục lần chạy

Official order ngẫu nhiên có seed cố định 42, được lưu trong `official_metadata.json`. Run order của baseline đã thực hiện:

| Block | Thứ tự |
|---|---|
| 1 | PhoBERT → NB → RF → ViSoBERT → LR |
| 2 | PhoBERT → RF → LR → ViSoBERT → NB |
| 3 | PhoBERT → NB → RF → LR → ViSoBERT |

Để chạy toàn bộ official benchmark từ runner:

```powershell
python -m experiments.model_streaming_benchmark official
```

Để chạy một model/block thủ công, sau pilot và freeze:

```powershell
python -m experiments.model_streaming_benchmark run --model lr --block 1
python -m experiments.model_streaming_benchmark run --model nb --block 1
python -m experiments.model_streaming_benchmark run --model rf --block 1
python -m experiments.model_streaming_benchmark run --model phobert --block 1
python -m experiments.model_streaming_benchmark run --model visobert --block 1
```

Thay `--block` bằng 2 hoặc 3 theo run order. Mỗi lệnh chạy đồng bộ một repetition; chờ xong rồi mới bắt đầu lệnh kế tiếp. Runner kiểm tra frozen configuration, model versions, workload checksum, pilot và từ chối repetition đã completed. Chỉ chạy block còn thiếu. Nếu lệnh lỗi, xem metadata/errors trước; status failed/incomplete được giữ trong comparison và không tự coi là run hoàn tất. Không chạy đồng thời hai runner trên cùng broker/topics/checkpoints.

Tham số cần cố định official gồm workload/order seed, model artifacts, offered rate, partitions, Spark/runtime limits, thread/batch/trigger, warm-up, measurement, drain, sampling và instrumentation. Chỉ sửa `configs/experiments.yaml` trước khi đóng băng protocol; mọi thay đổi cấu hình tạo một protocol khác, không gộp với các repetition cũ.

Trong log, theo dõi readiness → cache/model load → warm-up → measurement → producer stopped → drain/reconciliation → completed. Có thể dừng terminal bằng Ctrl+C nếu cần; runner ghi trạng thái và cleanup tiến trình theo signal. Sau khi bị dừng, kiểm tra status, raw logs và comparison trước khi tiếp tục; không chạy lại block đã completed.

## F. Theo dõi hệ thống trong terminal riêng

```powershell
docker stats
docker compose logs -f kafka postgres
docker compose logs -f spark-sentiment postgres-consumer
```

Spark UI mặc định: `http://localhost:4040` khi Spark container đang chạy. Quan sát job/query progress, input rows, batch duration, failed tasks và trạng thái streaming. Spark UI port có thể chỉ tồn tại trong thời gian run.

Liệt kê topic và offsets:

```powershell
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list
docker exec ytblc-kafka /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic <topic-name>
```

Topic cụ thể được ghi trong `metadata.json` của run. Kiểm tra PostgreSQL qua kết quả `database_metrics.csv`/`reconciliation.csv`; mỗi repetition dùng schema riêng và raw metadata ghi tên schema/group. Không xóa volume để xử lý lỗi benchmark.

## G. Raw output và kiểm tra

Run raw metrics nằm dưới `output/experiments/<run_id>/`; summary chính nằm ở `output/experiments/model_streaming_benchmark/`.

| File | Nguồn/nội dung | Dùng cho |
|---|---|---|
| `producer_metrics.csv` | producer: attempted/acknowledged timestamps/status | offered/ack throughput, cohort latency |
| `spark_progress.jsonl` | Spark listener: `batchId`, timestamp, `numInputRows`, `durationMs.triggerExecution`, offsets | Spark batch latency/size, processed offsets |
| `batch_metrics.csv` | Spark app: input/output, `batch_duration_ms`, Kafka write status | application batch duration, successful batches |
| `latency_metrics.csv` | event-to-DB commit timestamps/status | E2E latency, pooled distributions |
| `lag_metrics.csv` | partition lag theo sampled_at/type | peak/final lag, drain, lag chart |
| `resource_metrics.csv` | Docker stats theo service/time | CPU/RAM mean/peak và sampling interval |
| `database_metrics.csv` | DB poll/insert/duplicate/fail counts | DB throughput, integrity |
| `reconciliation.csv` | đối chiếu acknowledged với persisted IDs | missing, unexpected, completeness |
| `summary.csv` | metrics tính lại từ raw của run | rà soát run-level aggregation |
| `comparison.csv` | một hàng cho mỗi official run | kết quả chi tiết/repetition |
| `model_summary.csv` | mean, sample SD, min/max, sample count theo model | tổng hợp năm model |
| `benchmark_metadata.json` | config, versions/checksums, run order, định nghĩa/giới hạn | tái lập và phương pháp |

Throughput = count trong window / window seconds. Mean latency = tổng sample latency / sample count. P50/P95/P99 lấy percentile tuyến tính của sample đã sắp xếp (p=(n−1)q với nội suy). Sample SD giữa repetitions dùng ddof=1. Mean run-level P95 là trung bình P95 từng run; pooled P95 được tính trực tiếp từ raw latency samples và là số khác. Completeness = persisted unique / acknowledged unique; error rate = lỗi / số attempts tương ứng. Không loại outlier nếu không có tiêu chí định trước.

## H. Notebook và hình

Chọn kernel project `.venv`, từ root:

```powershell
python -m pip install jupyterlab pandas numpy matplotlib
python -m jupyter lab notebooks/exp03_streaming_benchmark.ipynb
```

Chọn **Restart Kernel and Run All**. Notebook đọc lại raw runs, dựng bảng cấu hình/message accounting/throughput-batch/E2E/resources/offline-online, tính thống kê qua repetitions, và đối chiếu CSV summary. Hình chính thức ở `output/experiments/model_streaming_benchmark/figures/`, PNG 300 DPI; notebook hiển thị các hình. Chỉ dùng metric có raw evidence; thiếu thì để unavailable/N/A.

## I. Checklist hoàn tất

- [ ] Docker host/resources, images, deployment artifact versions/checksums và dependencies được ghi nhận.
- [ ] Kafka và PostgreSQL healthy; workload checksum đúng và phân phối 1.500 message/domain.
- [ ] Pilot cả năm model completed, cache/load/lag/resource/drain được kiểm tra.
- [ ] Configuration được freeze trước official repetitions.
- [ ] 15 official runs: 3 blocks × 5 model; statuses/errors/reconciliation đã xem.
- [ ] Raw Spark progress đối chiếu với batch metrics; summary được tái tính.
- [ ] Notebook chạy Restart Kernel and Run All; bảng và figures phù hợp dữ liệu.
- [ ] Giới hạn CPU/single-node, sampling interval, online-label availability và biến động repetitions được nêu khi viết kết quả.

## J. Xử lý lỗi thường gặp

- **Kafka/PostgreSQL chưa ready**: `docker compose ps`, kiểm tra logs, chờ healthcheck rồi chạy lại lệnh sau khi xác nhận runner đã dừng.
- **Port conflict**: kiểm tra listener trên 9092/DB port/4040; xử lý process gây xung đột có chủ đích, không đổi ports giữa các repetition.
- **Spark connector/dependency**: dùng runtime image được ghi trong config/metadata; xác minh logs và image ID, không tự pull/nâng cấp phiên bản.
- **Docker OOM/model load failure**: xem container exit code, `docker stats`, memory limit, artifact path/checksum; giảm tải hệ thống nền trước run mới, không thay allocation model riêng lẻ.
- **Warm-up timeout**: xem log Spark, Kafka readiness và model cache; phân biệt startup chậm với lỗi load; không tính pilot lỗi thành completed.
- **Drain timeout/backlog còn lại**: xem input/output lag, `reconciliation.csv` và pending count; ghi incomplete nếu chưa xử lý hết, không sửa status bằng tay.
- **Missing metrics/Kafka lag unavailable**: xem file `errors.csv`, collector log và quyền truy cập broker/group offsets; metric thiếu ghi unavailable.
- **Latency âm**: kiểm tra timestamp nguồn và đồng hồ host/container; không clamp về 0 hoặc loại mẫu âm âm thầm.
- **Thiếu official runs**: chạy tiếp đúng model/block chưa completed; CLI từ chối block completed và kiểm tra frozen checksum/version.
- **Workload checksum sai**: dừng chạy, phục hồi workload nguyên bản từ bản lưu có checksum xác nhận; không cập nhật metadata để khớp file đã sửa.
- **Topic/checkpoint conflict**: chờ runner trước cleanup xong, xem run metadata/topic/checkpoint cụ thể; không xóa database volume hoặc output lịch sử để chữa lỗi.

## K. Phân tích thực nghiệm

Diễn giải throughput cùng lag và accounting: throughput thấp hơn 30 msg/s hoặc lag tăng thể hiện pipeline chưa theo kịp offered rate trong phần cửa sổ quan sát; drain có thể xử lý hết backlog sau measurement. So sánh Spark trigger latency với application batch duration và E2E riêng. Báo cáo mean ± sample SD/min/max theo repetitions; ba lần chạy mô tả biến động chứ không tự chứng minh ý nghĩa thống kê. So sánh Macro F1 offline với latency/resource như trade-off; không chọn model tự động. Không suy rộng kết quả CPU/single-node sang GPU hay cluster.

## L. Tạo campaign mới, chạy riêng từng repetition

Các lệnh cũ không có `--campaign` chỉ dành cho thư mục legacy Phase 3.9. Đặt một tên mới gồm chữ thường, số, `_` hoặc `-` (tối đa 32 ký tự); runner lưu kết quả tổng hợp tại `output/experiments/campaigns/<tên>`, còn mỗi raw run có run ID mới mang tiền tố campaign. Không dùng lại tên campaign cũ cho một thí nghiệm mới.

```powershell
$campaign = "exp03_20261211"
python -m experiments.model_streaming_benchmark --help
docker version
docker compose ps
docker compose up -d kafka postgres
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list
docker exec ytblc-postgres pg_isready
python -m json.tool models/deployment/manifest.json
```

Pilot từng model, chờ mỗi lệnh hoàn tất và xem `pilot.csv` trong thư mục campaign:

```powershell
foreach ($model in @("lr", "nb", "rf", "phobert", "visobert")) {
    python -m experiments.model_streaming_benchmark pilot --model $model --campaign $campaign
}
python -m experiments.model_streaming_benchmark freeze --campaign $campaign
Get-FileHash "output/experiments/campaigns/$campaign/raw_workload.jsonl" -Algorithm SHA256
```

Chạy từng official repetition. Thứ tự trong mỗi block có thể theo lịch random seed 42 ở mục E. Ví dụ sau chạy tuần tự cả 15 lệnh riêng; có thể dừng sau từng lệnh để kiểm tra. Runner từ chối block đã completed. Không chạy hai runner đồng thời trên cùng broker.

```powershell
$orders = @(
    @("phobert", "nb", "rf", "visobert", "lr"),
    @("phobert", "rf", "lr", "visobert", "nb"),
    @("phobert", "nb", "rf", "lr", "visobert")
)
for ($block = 1; $block -le 3; $block++) {
    foreach ($model in $orders[$block - 1]) {
        python -m experiments.model_streaming_benchmark run --model $model --block $block --campaign $campaign
        Import-Csv "output/experiments/campaigns/$campaign/comparison.csv" |
            Select-Object model, block, run_id, status, error
    }
}
```

Sau mỗi run, runner tổng hợp `comparison.csv`, `model_summary.csv`, `offline_online_comparison.csv` và `benchmark_metadata.json` cho đúng campaign. Failed/incomplete vẫn được ghi ở `comparison.csv`; xem raw `metadata.json`, `errors.csv` và reconciliation trước khi chạy lại. `run_metadata.json` ghi lệnh manual mới nhất, còn `comparison.csv` giữ mọi repetition của campaign.

Có thể tổng hợp lại campaign đã chọn mà không chạy benchmark:

```powershell
python -m experiments.model_streaming_benchmark aggregate --campaign $campaign
```

Theo dõi luồng trong terminal riêng:

```powershell
docker stats
docker compose logs -f spark-sentiment postgres-consumer
docker compose logs -f kafka postgres
docker exec ytblc-kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --list
docker exec ytblc-postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT now();"'
```

Mở `notebooks/exp03_streaming_benchmark.ipynb`, đặt `CAMPAIGN = "exp03_20261211"`, rồi dùng **Restart Kernel and Run All**. Notebook đọc trực tiếp raw metrics, hiển thị audit, các bảng model-level và tạo lại đúng tám PNG 300 DPI trong `output/experiments/campaigns/$campaign/figures`. Muốn xem 15 run cũ, đặt `CAMPAIGN = "legacy_phase39"`. E2E pooled chỉ lấy message ID producer thuộc `phase=measurement` có `produced_at` trong measurement window; message commit trong drain vẫn thuộc cohort.
