# LogiX-VN Parcel Image Classifier --- Design

> **Status: draft.** This document is a working design scaffold. Values
> that depend on benchmark outputs or workload requirements are marked
> `TODO`; they must be replaced before submission. Do not treat
> placeholder zeros as measured results.

## 1. Ứng dụng và tải

**Ứng dụng:** LogiX-VN parcel image classifier (100 sorting stations)

**Người dùng:** Client applications gửi ảnh lên API để nhận prediction
từ mô hình computer vision.

**One-line:** Một inference service nhận ảnh, tiền xử lý, chạy model
trên GPU và trả prediction về client.

### Workload assumptions

-   Request chính: một ảnh đầu vào và một prediction response.
-   Peak arrival rate: `12000 requests/s` (giả định: 100 trạm × ~120 img/s, 6 camera × 20 fps).
-   Peak-to-average ratio: `3`.
-   p95 latency SLO: `200 ms`.
-   Nguồn số liệu tải: giả định (xem `assumption_why` trong `design.yaml`).

Không được suy ra peak RPS từ throughput training. Training throughput
(images/s) và serving request rate (requests/s) là hai đại lượng khác
nhau; cần benchmark inference riêng với batch size và concurrency dự
kiến.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

Các thành phần cần đo độc lập:

1.  **Pre-processing:** thời gian decode/resize/normalize ảnh.
2.  **Inference:** GPU execution time, GPU utilization, memory
    utilization và throughput.
3.  **Post-processing:** thời gian chuyển output và tạo response.
4.  **Queueing:** thời gian request chờ trước khi được worker xử lý.

### Evidence cần bổ sung

  ------------------------------------------------------------------------------------------
  Metric                                     Kết quả Nguồn
  --------------------- ---------------------------- ---------------------------------------
  GPU inference                      `4754.2 img/s` `results/s1.json`
  throughput                                         
  (`X_gpu_img_s`)                                    

  Cold-start time                        `0.294 s` `results/s1.json`
  (`T_cold_s`)                                       

  p95 queue wait ---                       `1 s` `results/s2/autoscale_queue_sim.json`
  queue policy                                       

  p95 queue wait ---                     `160 s` `results/s2/autoscale_cpu_sim.json`
  CPU policy                                         
  ------------------------------------------------------------------------------------------

**Cách diễn giải:** Nếu GPU utilization cao và throughput không tăng khi
tăng concurrency, GPU có thể là bottleneck. Nếu queue wait tăng trong
khi CPU utilization thấp, CPU-based autoscaling có thể phản ứng chậm với
backlog. Cần dùng profiling và load-test results để xác nhận, không kết
luận chỉ từ một metric.

## 3. Sizing

Với mỗi tier:

-   `λ = peak_rps × load_share`
-   `X` = throughput bền vững của một replica (requests/s).
-   `ρ` = target utilization.
-   `replicas_peak = ceil(λ / (X × ρ))`
-   `W` = thời gian một request ở trong tier (giây).
-   `in_flight = λ × W`

| Tier | λ (requests/s) | X (requests/s/replica) | ρ | Peak replicas | W (s) | In-flight |
|---|---:|---:|---:|---:|---:|---:|
| decode-preprocess | 12000 | 2740 | 0.7 | 7 | 0.004 | 48 |
| gpu-inference | 12000 | 4754 | 0.7 | 4 | 0.02 | 240 |

`X_gpu_img_s` từ benchmark chỉ có thể dùng trực tiếp làm `X` nếu một
request tương ứng đúng một ảnh, và benchmark được chạy với cùng model,
preprocessing, batch size, hardware, precision và concurrency như
serving deployment. Nếu không, phải đo hoặc quy đổi có giải thích.

## 4. Kiến trúc

``` text
                 ┌─────────────────────┐
Client ─────────▶│ API Gateway / Ingress│
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Request validation  │
                 │ + admission control │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Queue / Dispatcher  │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ GPU Inference Worker│
                 │ decode/preprocess   │
                 │ model inference     │
                 │ postprocess         │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Prediction response │
                 └─────────────────────┘
```

### Request flow

1.  Ingress nhận request, xác thực payload và áp dụng giới hạn kích
    thước.
2.  Admission control từ chối hoặc trì hoãn request khi queue vượt
    ngưỡng.
3.  Dispatcher chuyển request đến inference worker.
4.  Worker tiền xử lý ảnh, chạy model và hậu xử lý kết quả.
5.  API trả prediction cùng request ID và latency metadata.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

**GPU model:** Tesla T4 (1 GPU mỗi replica).

**GPU count:** 4 ở peak (`replicas_peak` = 4, 1 GPU mỗi replica), tối thiểu 1.

**Sharing mode:** `dedicated`.

Nguyên tắc lựa chọn:

-   Dùng `dedicated` khi cần isolation và latency ổn định.
-   Dùng `MIG` nếu GPU hỗ trợ MIG và cần phân vùng tài nguyên có
    isolation phần cứng.
-   Dùng `MPS` khi workload CUDA có thể chia sẻ GPU hiệu quả và mô hình
    triển khai hỗ trợ.
-   Dùng `time-slicing` khi chấp nhận chia sẻ theo thời gian và mức độ
    ảnh hưởng latency đã được benchmark.
-   Không mặc định một GPU có thể chạy một số replica cố định nếu chưa
    đo VRAM peak và concurrency.

## 6. Manifest

Manifest dự kiến đặt tại `manifests/`. Chọn resource kind phù hợp với
cách triển khai thực tế:

-   `Deployment`: inference server chạy liên tục, autoscale theo tải.
-   `InferenceService`: nếu dùng KServe hoặc nền tảng tương thích.
-   `Job`: tác vụ inference theo lô, không phục vụ request online.
-   `JobSet`: workload batch phân tán.
-   `serverless` / `managed`: dịch vụ do nhà cung cấp quản lý.

### Manifest checklist

-   [ ] Container image và version model được pin.
-   [ ] CPU, memory và GPU requests/limits được khai báo.
-   [ ] Readiness, liveness và startup probes được cấu hình.
-   [ ] Autoscaling signal khớp với bottleneck đã đo.
-   [ ] Queue depth/concurrency có metric và alert.
-   [ ] Có request timeout, retry policy và admission control.
-   [ ] Secret/API key được quản lý qua Secret hoặc secret manager.
-   [ ] Có rolling update và rollback strategy.

## 7. Khi nó hỏng

  -----------------------------------------------------------------------
  Failure mode            Detect                  Respond
  ----------------------- ----------------------- -----------------------
  GPU worker hết VRAM     Container restart, CUDA Giới hạn
  hoặc CUDA OOM           OOM log, GPU memory gần batch/concurrency, giảm
                          giới hạn                memory footprint,
                                                  restart worker và scale
                                                  out nếu còn capacity

  Queue backlog tăng      Queue depth và p95      Scale theo
  nhanh                   queue wait vượt ngưỡng  queue/concurrency, áp
                                                  dụng admission control
                                                  và trả 429/503 khi quá
                                                  tải

  Model artifact không    Startup probe fail,     Không nhận traffic vào
  tải được                model load error        replica lỗi, rollback
                                                  artifact/version và
                                                  kiểm tra object storage

  Input ảnh lỗi hoặc quá  Validation error rate   Reject sớm bằng 4xx,
  lớn                     tăng, payload size vượt giới hạn kích thước và
                          limit                   kiểm tra định dạng
                                                  trước khi đưa vào queue

  GPU node không khả dụng Node condition, pod     Reschedule sang node
                          pending, GPU            pool dự phòng; degrade
                          allocatable giảm        sang CPU nếu SLO cho
                                                  phép
  -----------------------------------------------------------------------

Các ngưỡng alert cụ thể cần điền sau khi xác định SLO và baseline
production.

## 8. Chi phí và một phương án rẻ hơn

### Cost model

Chi phí GPU/ngày:

`gpu_hours_per_day × gpu_hour_usd`

Chi phí GPU trên 1.000 requests:

`(gpu_hours_per_day × gpu_hour_usd / requests_per_day) × 1000`

Cần tính riêng peak và average:

-   `gpu_hours_per_day_min`: mức sử dụng tối thiểu khi tải thấp.
-   `gpu_hours_per_day_peak`: tổng GPU-hours theo lịch tải peak trong
    một ngày, không phải chỉ số replica peak nhân 24 nếu peak không kéo
    dài cả ngày.
-   `usd_per_1k_requests`: phải dùng tổng request count cùng khoảng thời
    gian với GPU-hours.

### Phương án rẻ hơn

1.  Scale-to-zero hoặc scale về replica tối thiểu thấp khi không có tải,
    nếu cold-start vẫn đáp ứng SLO.
2.  Dynamic batching để tăng throughput/GPU-hour, nhưng phải đo ảnh
    hưởng đến p95 latency.
3.  Dùng precision thấp hơn (FP16/BF16) nếu model và hardware hỗ trợ,
    đồng thời kiểm tra accuracy.
4.  Dùng GPU sharing chỉ khi benchmark cho thấy chi phí giảm mà latency
    và isolation vẫn đạt yêu cầu.
5.  Nếu workload không cần phản hồi tức thì, chuyển sang batch inference
    trên GPU rẻ hơn hoặc spot/preemptible capacity.

------------------------------------------------------------------------

# Section 3 · Machine-readable half

Xem `design.yaml` (cùng thư mục). Các con số trong file này lấy từ đó.

### Cost (từ `design.yaml`)

| Chỉ số | Giá trị |
|---|---:|
| `gpu_hour_usd` | 0.526 |
| `gpu_hours_per_day_min` | 24 |
| `gpu_hours_per_day_peak` | 96 |
| `usd_per_1k_requests` (GPU, ở peak) | 0.0000487 |

## Trước khi nộp

-   [ ] Thay toàn bộ `TODO` và placeholder `0` bằng số liệu/giả định có
    nguồn.
-   [ ] Đảm bảo
    `replicas_peak = ceil(peak_rps × load_share / (per_replica_rps × target_util))`.
-   [ ] Đảm bảo `in_flight = peak_rps × load_share × latency_s`.
-   [ ] Đảm bảo `X_gpu_img_s` và `T_cold_s` khớp chính xác với
    `results/s1.json`.
-   [ ] Đảm bảo hai queue wait khớp chính xác với file autoscale S2.
-   [ ] Đảm bảo cost được tính từ GPU-hours, GPU hourly price và request
    volume cùng khoảng thời gian.
-   [ ] Đảm bảo kiến trúc, manifest và `design.yaml` mô tả cùng một
    deployment.
