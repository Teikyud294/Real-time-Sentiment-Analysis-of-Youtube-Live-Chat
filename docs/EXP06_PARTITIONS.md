# EXP06 — Hướng dẫn Kafka Partition Scalability

## 1. Mục tiêu và phạm vi

EXP06 đo tác động của số **input partitions** (1, 2, 4, 8) lên throughput, Spark micro-batch latency, E2E latency, Kafka lag, tài nguyên và độ tin cậy. Mỗi Kafka partition là một log có offset riêng; Kafka chỉ đảm bảo thứ tự trong partition đó. Spark `local[4]` có tối đa bốn task slots, nhưng số source partitions không tự động bằng số tasks chạy đồng thời. Tăng partitions có thể tăng overhead và không vượt giới hạn offered rate hoặc CPU.

LR Hybrid Balanced (`ml09_final_lr_candidate`) và 100 msg/s đã được người dùng xác nhận cho EXP06. `selected_model.json` ghi `confirmation_status=confirmed`; `exp06_stable/frozen_configuration.json` ghi protocol, lịch chạy và checksum workload official. EXP03 dùng Spark `local[1]`; EXP06 dùng `local[4]`, vì vậy không coi hai thí nghiệm là cùng protocol.

Official chỉ thay input partition count. Model/checksum, raw workload và thứ tự phát, offered rate, output partitions=4, replication factor=1, Spark resources, `maxOffsetsPerTrigger=1000`, trigger 1 giây, inference batch 128/1 thread, DB batch 500 và instrumentation basic đều cố định. Không đổi repartition/coalesce hoặc Spark SQL shuffle setting giữa các cấu hình; code hiện không thêm các thao tác đó. Peak concurrent tasks chưa được đo trực tiếp thì ghi `unavailable`.

## 2. Kiểm tra môi trường

Chạy trong PowerShell tại project root, chọn `.venv` của project:

```powershell
Set-Location D:\TEIKYUD\YTB_LIVE_SENTIMENT
.\.venv\Scripts\Activate.ps1
$campaign = "exp06_stable"
python -m experiments.partition_scalability --help
python -m experiments.partition_scalability check --campaign $campaign
docker version
docker compose ps
docker compose up -d kafka postgres
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --list
docker exec ytblc-postgres pg_isready
```

`check` xác minh model version/checksum và hiển thị trạng thái xác nhận. Tên campaign gồm 1–16 ký tự chữ thường, số hoặc `_`, bắt đầu bằng chữ; dùng tên mới cho đợt chạy khác. Raw runs nằm ở `output/experiments/<run_id>`, còn bảng và workload ở `output/experiments/partition_scalability/<campaign>`.

## 3. Preliminary pilots — Stage A

Pilot tham chiếu dùng P4, `local[4]`, warm-up 30 giây, measurement 60 giây; các mức 30, 50, 100, 200 msg/s chạy **tuần tự**. Mức 500 là tùy chọn nếu các mức trước chưa đủ phân biệt hoặc chưa quá tải. Lệnh `pilot` không có `--rate` chạy sweep 30→50→100→200 và dừng khi một run không completed. Để kiểm tra từng mức và đọc kết quả trước khi tăng tải:

```powershell
$pilotCampaign = "exp06_new"
python -m experiments.partition_scalability pilot --campaign $pilotCampaign --rate 30
python -m experiments.partition_scalability pilot --campaign $pilotCampaign --rate 50
python -m experiments.partition_scalability pilot --campaign $pilotCampaign --rate 100
python -m experiments.partition_scalability pilot --campaign $pilotCampaign --rate 200
# Chỉ khi thực sự cần:
python -m experiments.partition_scalability pilot --campaign $pilotCampaign --rate 500
```

Có thể kiểm tra ngắn P1/P8 tại cùng rate bằng `pilot --partitions 1` hoặc `pilot --partitions 8`; mỗi cặp rate/partition chỉ chạy một pilot completed. Campaign `exp06_stable` đã freeze nên runner từ chối thêm pilot vào campaign này; nếu cần P2 pilot bổ sung, dùng campaign mới và giữ nó ngoài official summary. Không chạy hai runner đồng thời trên cùng Docker host. Nếu OOM, drain timeout, backlog tăng mạnh hoặc run failed/incomplete, dừng tăng rate và xem raw logs.

Workload lấy raw YouTube Live Chat ba domain qua seed 42, sampling cân bằng. `workload_metadata.json` ghi source counts, domain distribution, SHA256, unique source, replayed instances, replay fraction và text length. Khi nguồn không đủ cho rate cao, sampling lặp theo chu kỳ; mỗi workload instance có `workload_index` và khi phát nhận message ID riêng theo run ID. Replay instances không phải mẫu chat độc lập mới. Pilot mỗi rate có workload riêng; official sau freeze dùng **một** workload cố định cho mọi P/repetition.

Producer hiện dùng Kafka key ổn định từ `workload_index` cho workload replay, nên cùng instance có cùng key qua các run dù `message_id` mang run ID riêng. Freeze kiểm tra reference pilot đã ghi `partition_key_strategy=workload_index_v1` trong raw `metadata.json`. Các pilot lịch sử chạy trước thay đổi này cần giữ riêng, không dùng làm reference pilot của frozen official campaign.

Xem kết quả:

```powershell
Import-Csv "output/experiments/partition_scalability/$campaign/pilot.csv" |
    Select-Object rate,partitions,status,producer_msg_s,spark_msg_s,database_msg_s,e2e_p95_ms,input_lag_peak,spark_cpu_mean,spark_ram_peak_mib,drain_seconds
Get-Content "output/experiments/partition_scalability/$campaign/pilot_workloads/p4_r100/workload_metadata.json"
```

Chọn rate đủ cao để thấy khác biệt xử lý nhưng P4 còn drain và reconciliation ổn định. Không mặc định rate cao nhất hoặc gọi pilot là maximum sustainable throughput. Người dùng xác nhận model **và** rate trước freeze.

## 4. Freeze và official — Stage B

Model và rate đã được xác nhận; lệnh `freeze` đã chạy thành công với 100 msg/s. Runner đối chiếu pilot P4 completed, model checksum, frozen profile và workload SHA256. Official workload gồm 15.000 instances (3.000 warm-up, 12.000 measurement), SHA256 `deb94cf8aebd8770d59d4918f8a50e23b6b5bd05cc6efd603099dcffcaf846b9`, không có replay. Đây là checksum riêng, khác workload pilot 60 giây. Kiểm tra freeze trước khi chạy:

```powershell
python -m experiments.partition_scalability freeze --campaign $campaign --rate 100
Get-Content "output/experiments/partition_scalability/$campaign/frozen_configuration.json" -Raw | ConvertFrom-Json |
    Select-Object -ExpandProperty run_schedule
```

Thứ tự randomized block cố định seed 42; chạy từng dòng, **không chạy đồng thời**:

```powershell
python -m experiments.partition_scalability run --campaign $campaign --partitions 4 --repetition 1
python -m experiments.partition_scalability run --campaign $campaign --partitions 2 --repetition 1
python -m experiments.partition_scalability run --campaign $campaign --partitions 8 --repetition 1
python -m experiments.partition_scalability run --campaign $campaign --partitions 1 --repetition 1
python -m experiments.partition_scalability run --campaign $campaign --partitions 8 --repetition 2
python -m experiments.partition_scalability run --campaign $campaign --partitions 4 --repetition 2
python -m experiments.partition_scalability run --campaign $campaign --partitions 1 --repetition 2
python -m experiments.partition_scalability run --campaign $campaign --partitions 2 --repetition 2
python -m experiments.partition_scalability run --campaign $campaign --partitions 2 --repetition 3
python -m experiments.partition_scalability run --campaign $campaign --partitions 8 --repetition 3
python -m experiments.partition_scalability run --campaign $campaign --partitions 4 --repetition 3
python -m experiments.partition_scalability run --campaign $campaign --partitions 1 --repetition 3
```

Nếu muốn chủ động chạy cả 12 run tuần tự theo cùng lịch: `python -m experiments.partition_scalability official --campaign $campaign`. Freeze không tự khởi chạy lệnh này. Runner từ chối slot đã completed, giữ failed/incomplete trong `comparison.csv`. Mỗi run tạo input/output topic, checkpoint, DB schema và consumer group riêng; không đụng EXP03.

```powershell
python -m experiments.partition_scalability analyze --campaign $campaign
Import-Csv "output/experiments/partition_scalability/$campaign/comparison.csv" |
    Select-Object partitions,repetition,run_id,status,error
```

`analyze` chỉ đánh dấu completed khi đủ 12 slot completed; trước đó ghi incomplete và missing slots. `partition_summary.csv` chỉ tổng hợp runs completed, còn `comparison.csv` giữ mọi trạng thái.

## 5. Quan sát hệ thống và raw evidence

```powershell
docker stats
docker compose logs -f kafka postgres
docker compose logs -f spark-sentiment postgres-consumer
$run = Import-Csv "output/experiments/partition_scalability/$campaign/pilot.csv" | Select-Object -Last 1
$runMeta = Get-Content "output/experiments/$($run.run_id)/metadata.json" -Raw | ConvertFrom-Json
docker exec ytblc-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --describe --topic $runMeta.input_topic
docker exec ytblc-kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --list
docker exec ytblc-postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT now();"'
```

Spark UI cổng 4040 có thể xuất hiện khi container Spark đang chạy; xem stages/tasks nếu cổng được publish. `stage_metrics.csv` có worker PID/partition task, `spark_progress.jsonl` có batchId, numInputRows, `triggerExecution` và `addBatch`. `producer_metrics.csv` có ack partition/offset; `lag_metrics.csv` có snapshots theo partition; `resource_metrics.csv` có CPU/RAM. `reconciliation.csv` cho acknowledged/output/persisted IDs. Topic chính xác nằm trong `metadata.json` của raw run. Không suy peak concurrent tasks chỉ từ số Kafka partitions.

## 6. Công thức và measurement cohort

- Measurement producer IDs: acknowledged, `phase=measurement`, `produced_at` trong `[window.start, window.end)`.
- `pilot.csv`/`comparison.csv` completeness = unique persisted IDs / unique acknowledged IDs của toàn run. Notebook tính thêm measurement completeness = persisted measurement IDs / acknowledged measurement IDs. Message hoàn thành trong drain vẫn được tính completeness và E2E.
- Producer/Spark/DB throughput: event count riêng của mỗi stage trong fixed measurement window / window seconds, đơn vị messages/s. Active processing throughput nếu thiếu dữ liệu tương ứng ghi unavailable.
- Spark batch latency: `durationMs.triggerExecution` của completed non-empty batch trọn window, ms/batch. Boundary batches có count riêng; `batch_duration_ms` của application là metric khác.
- E2E latency: DB commit observed − producer `produced_at`, chỉ measurement IDs, ms/message; không cắt tail.
- Lag: tổng `(latest offset − processed/committed offset)` trên mọi partition tại cùng sample timestamp; peak/mean/final không thay thế nhau.
- Speedup(P)=Spark throughput(P)/throughput(P1); normalized speedup=Speedup/P. E2E P95 reduction (%)=(P1 P95−P P95)/P1 P95×100. Mean và sample SD (`ddof=1`) tính trên run-level trước khi tổng hợp.

## 7. Notebook, figures và hoàn thành

Mở `notebooks/exp06_partitions.ipynb`, chọn kernel `.venv`, giữ `CAMPAIGN="exp06_stable"` rồi **Restart Kernel and Run All**. Notebook hiện hiển thị pilot và 12 official runs, tính trực tiếp raw metrics bằng Pandas, đối chiếu CSV và tạo tám figures PNG 300 DPI. Nếu chọn campaign chưa đủ run, các bảng và figures official sẽ báo unavailable. Không gọi kết quả EXP03 `local[1]` là baseline `local[4]`.

Checklist: model/checksum xác minh; pilot rate/status và lag/drain được xem; workload SHA256 và replay fraction đã ghi; mọi partition nhận dữ liệu; worker cache không reload sau warm-up; model/rate được xác nhận; frozen config cố định; 12 official slots accounted; raw evidence và `comparison.csv` khớp; notebook chạy hết không lỗi. Chỉ khuyến nghị partition count sau khi đủ bằng chứng.

Stage A có sweep lịch sử trong campaign `exp06_pilot` (30/50/100 completed; 200 incomplete) và pilot khóa Kafka ổn định trong `exp06_stable` (P1/P4/P8, 100 msg/s, đều completed). Ba pilot P1/P4/P8 dùng cùng workload checksum; đây chỉ là một lần chạy mỗi cấu hình, chưa phải kết quả scalability chính thức. Pilot 200 có 11.996/12.000 message được phát trong measurement window, dù cả 18.000 message của toàn run đã được lưu; giữ trạng thái incomplete. Bốn message cuối được phát sau `window.end` khoảng 15 ms; Kafka xác nhận và PostgreSQL lưu đầy đủ. `pilot.csv` được tính lại từ raw cho E2E cohort đúng `produced_at` và bổ sung maximum; raw run summaries ban đầu được giữ để kiểm toán.

Official `exp06_stable` đã hoàn thành 12/12 run: 180.000/180.000 message được lưu, 144.000/144.000 message thuộc measurement cohort có E2E sample, không missing/duplicate/unexpected/processing failure và lag cuối bằng 0. Với offered rate 100 msg/s trên CPU single-node, mean Spark throughput của P1/P2/P4/P8 lần lượt là 99,15/98,76/98,68/97,69 msg/s; mean run-level E2E P95 lần lượt là 1772,55/1931,08/2441,60/3502,25 ms. P1 có latency, peak lag và RAM thấp nhất trong ba repetitions, nên được **đề xuất cho workload này**. Chưa đổi production partitions. Ba repetitions cho SD mô tả; chưa chứng minh ý nghĩa thống kê hoặc kết luận ở offered rate khác. P8 có bốn worker PID quan sát được trên `local[4]`; dữ liệu hiện có không xác nhận chính xác peak concurrent tasks hay tách riêng chi phí scheduling/JVM-Python/dictionary.

Nếu run failed/incomplete, xem `errors.csv`, `spark.log`, `database.log`, `producer.log`, `lag_metrics.csv` và `metadata.json` của run ID; không sửa status bằng tay hoặc xóa raw run. Nếu thiếu lag/resource samples, ghi unavailable và kiểm tra collector/container trước khi tiếp tục. Nếu checksum workload khác frozen file, dừng official; không sửa metadata cho khớp.
