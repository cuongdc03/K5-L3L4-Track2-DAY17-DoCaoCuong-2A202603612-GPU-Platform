# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Do Cao Cuong
- MSSV: 2A202603612
- Lớp: K5 - L3L4 - Track2
- Email: 26ai.cuongdc@vinuni.edu.vn
- Link repo bài nộp: https://github.com/cuongdc03/K5-L3L4-Track2-DAY17-DoCaoCuong-2A202603612-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026 (theo ngày commit trong repo; kiểm tra lại với lịch lớp)
- Môi trường S1 và laptop S2: S1 chạy trên Colab (Tesla T4, 2 vCPU, Python 3.13.16, torch 2.14.1+cu130); S2/S3 chạy trên laptop macOS arm64 (10 CPU, Python 3.14.8)
- Nguồn S1: số đo GPU thật của mình (không dùng fixture); chạy trên Colab T4.

## 2. Tóm tắt cách làm

**S1.** Mình chạy baseline trên Colab T4 và đọc profile: CPU 1.37 s so với CUDA ~0.5 s, mỗi step chờ batch 8.5 ms trên tổng 30.7 ms, nên GPU đang đói dữ liệu. Mình tối ưu từng bước (gpu-preproc → batch-64 → amp → infer-fp16) và export `infer-fp16`. Kết quả: infer 1791 → 4754 img/s (~2.66×), train ~4.5× so với baseline, agreement 0.9975.

**S2.** Mình lưu dự đoán trước khi đo (commit `c974638`), sau đó chạy matrix 3 workload × 3 cách chạy với 8 worker, đo scaling W1 theo Amdahl, viết shard và hai policy autoscale (CPU, queue). Policy queue có p95 wait 1 s, còn policy CPU là 160 s.

**S3.** Mình thiết kế hệ thống phân loại ảnh bưu kiện cho 100 trạm (LogiX-VN), 12.000 img/s ở đỉnh. Số per-replica của tầng GPU lấy từ S1, tín hiệu scale lấy từ S2. Có 3 manifest.

**Hoàn thành:** S1, S2 và S3 đều đã nộp; `grade` public ước tính 66–67 điểm. **Giới hạn bằng chứng:**
- S1 chỉ chạy một lần mỗi tag nên không có khoảng tin cậy. Nhiễu giữa các lần là có thật: train 3012 → 3264 img/s khi infer-fp16 không đổi code train.
- S2/S3 chạy trên laptop 10 CPU chứ không phải máy chủ.
- Các giá trị có đánh dấu `[A]` trong `design.yaml` là giả định, chưa đo.

## 3. Kết quả và bằng chứng

### S1 — GPU

Xem [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và [s1.json](../../results/s1.json).

- **Tag:** baseline → `gpu-preproc` → `workers-pin` (hoàn tác) → `batch-64` → `amp` → `infer-fp16`. Tag export là `infer-fp16`.
- **Raw benchmark:** `results/s1/bench_<tag>.json`; profile baseline nằm ở `results/s1/profile_baseline_summary.json` và `trace_baseline.json`.

| Tag | Train img/s | Infer img/s |
|---|---:|---:|
| baseline | 725 | 1791 |
| gpu-preproc | 1071 | 3071 |
| workers-pin | 961 | 2496 |
| batch-64 | 2366 | 4152 |
| amp | 3012 | 4080 |
| infer-fp16 | ~3264 | 4754 |

- **Thay đổi không giúp ích: `workers-pin`.** Train giảm 1071 → 961 img/s, infer giảm 3071 → 2496 img/s. Colab chỉ có 2 CPU, và sau gpu-preproc dataset chỉ còn cắt mảng uint8, nên chi phí worker lớn hơn lợi ích. Mình gộp 3 thay đổi trong một tag (workers, pin_memory, non_blocking) nên không biết thay đổi nào gây chậm. Mình đã revert (commit `75de205`).

### S2 — Cụm worker

Xem [dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md) và [s2.json](../../results/s2.json).

- **Dự đoán lưu trước matrix:** commit `c974638` (21:36 ngày 01/12/2026). Các commit đo nằm sau đó: `a5cc8e6` (spawn, processes, async), `eab3b22` (scale W1).
- **Matrix:** 12/12 ô chạy; số liệu ở `results/s2/matrix.json`.
- **Scaling W1 (processes):** S(2) = 1.91, S(4) = 3.29, S(8) = 3.40, hiệu suất giảm 95% → 82% → 43%. Mình chọn s ≈ 0.07 từ điểm n = 4.
- **Shard:** mỗi parcel xuất hiện đúng một lần, imbalance 1.03× (ngưỡng ≤ 1.25); `results/s2/shard.json`.
- **Hai policy:**

| | CPU | Queue |
|---|---:|---:|
| p95 wait | 160 s | 1 s |
| Vi phạm SLO 2 s | 95.1% | 0% |
| Worker-seconds | 243 | 560 |

  Chi phí của policy queue so với tham chiếu trên 6 seed public là ×1.09, ×1.00, ×0.84, ×1.01, ×1.13, ×0.97.

### S3 — Thiết kế scale

Xem [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) và các manifest trong `submission/s3/manifests/`: [01-decode-preprocess](../../submission/s3/manifests/01-decode-preprocess.yaml), [02-gpu-inference](../../submission/s3/manifests/02-gpu-inference.yaml), [03-gpu-inference-scaler](../../submission/s3/manifests/03-gpu-inference-scaler.yaml).

- **Ứng dụng:** bộ phân loại ảnh bưu kiện LogiX-VN, 100 trạm, đỉnh 12.000 img/s, SLO p95 200 ms.
- **Vị trí tám câu hỏi** (các mục trong `DESIGN.md`): 1. ứng dụng và tải · 2. nút thắt · 3. sizing · 4. kiến trúc · 5. GPU · 6. manifest · 7. khi hỏng · 8. chi phí và phương án rẻ hơn.
- **Bonus:** mình không làm bonus.

## 4. Quyết định kỹ thuật

1. **Export `infer-fp16` thay vì `amp`.** Sau amp, infer mới đạt 2.28× so với baseline, còn phần infer chưa có tối ưu riêng. FP16 + channels_last đưa infer từ 4080 lên 4754 img/s (p50 3.42 → 2.77 ms). Đổi lại, p95 tăng nhẹ (3.72 → 4.19 ms) và cold start tăng 0.20 → 0.29 s.
2. **Batch 16 → 64** là bước nhảy lớn nhất của train: 1071 → 2366 img/s (commit `cd05c79`), vì số step mỗi epoch giảm 625 → 157. Loss tail thấp hơn (1.873 → 1.626) nhưng mình không kết luận mô hình học tốt hơn, vì số lần update và learning rate đã đổi.
3. **Scale GPU tier theo queue depth, không theo CPU.** Mô phỏng ở S2 cho thấy CPU không phản ứng với backlog (p95 wait 160 s), còn queue thì phản ứng (1 s). Đổi lại, queue dùng nhiều worker-seconds hơn (560 so với 243), nhưng chi phí tính cả phạt SLO thì thấp hơn nhiều (560 so với 31.074).

**Con số mình bảo vệ được: 4 replica GPU ở đỉnh.**
- Công thức: `ceil(12000 / (4754 × 0.7)) = ceil(3.61) = 4`.
- `4754 img/s` là `X_gpu_img_s` trong `results/s1.json` (T4, fp16, channels_last, batch 16, đơn vị img/s mỗi replica). `0.7` là target utilization, đây là giả định.
- Nếu mỗi trạm chỉ gửi 60 img/s thì tải đỉnh còn 6.000 img/s, tức `ceil(6000 / 3328) = 2` replica. Nếu dùng chính `s1` ở mức tối ưu trung gian (amp, 4080 img/s) thì cần 5 replica.
- Cách này đúng cho đến khi nút thắt chuyển sang tầng decode-preprocess (CPU). Tầng đó cần 7 replica vì `3.29 / 0.0012 ≈ 2740 rps` mỗi replica (4 process, lấy từ S(4) ở S2).

## 5. Khó khăn và cách xử lý

- **Tag `workers-pin` làm chậm thay vì nhanh hơn.** Dấu hiệu: train 1071 → 961, infer 3071 → 2496 img/s. Cách xử lý: mình revert về gpu-preproc rồi mới tiếp tục sang batch-64. Bài học là gộp nhiều thay đổi trong một tag khiến mình không biết cái nào có hại.
- **p95 infer tăng ở `gpu-preproc`** (4.18 → 12.16 ms) dù p50 không đổi. Các batch chậm nằm thành cụm ở batch 88–95 (tối đa 24.4 ms), và p95 trở lại 3.57 ms ở lượt batch-64 dù code infer không đổi. Nguyên nhân mình đoán là contention hoặc đồng bộ GPU tạm thời, chưa chứng minh được.
- **S1 infer ban đầu chưa đạt ngưỡng 3.0× của grader** cho T4 (sau amp mới 2.28×). Mình thêm tag `infer-fp16` và đạt ~2.66×, vẫn dưới ngưỡng nên chỉ được 7/8 điểm mục này.
- **S2: dự đoán sai nhiều.** Chênh lệch lớn nhất là W3 async (đoán 1.0×, đo 7.56×). Mình đã đánh giá thấp async cho I/O-bound và threads cho hàm C giải phóng GIL (W2 threads 5.85×).
- **Giới hạn môi trường:** S1 chạy trên GPU thật (Colab T4), không dùng fixture. S2/S3 chạy trên laptop macOS arm64 nên số S2 không đại diện cho cụm Linux. Mình chưa đo memory usage của infer-fp16.

## 6. Tự đánh giá

- **Điểm script (`results/score_public.json`): 66–67 điểm.** S1: 6 mục đạt tối đa và infer 7/8. S2: toàn bộ đạt tối đa. S3: consistency 19/19.
- **Chưa đạt:** infer speed-up 2.66× so với ngưỡng 3.0× cho T4 (mất 1 điểm). Đây là điểm script ước tính; phần TA đọc (STACK, OPTIMISE, DESIGN, FINDINGS) và vấn đáp chưa được chấm.
- **Đối chiếu CP1–CP5:** mình chưa tự đối chiếu từng checkpoint theo [CHECKPOINTS.md](../../CHECKPOINTS.md) và cần làm bước này trước khi nộp.
- **Công cụ AI:** mình dùng Claude Code để soạn phần báo cáo này từ các file đã có trong repo (`OPTIMISE.md`, `FINDINGS.md`, `design.yaml`, `score_public.json`). Số liệu trong báo cáo được lấy từ các file đó; mình sẽ tự đọc lại và đối chiếu trước khi nộp.

## 7. Tài liệu tham khảo

- Repo đề bài: [K5-L3L4-Track2-Day17-GPU-Platform](https://github.com/VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform): code starter, grader, rubric.
- Định luật Amdahl (công thức S(n) dùng trong FINDINGS.md).
- Giá GPU on-demand `g4dn.xlarge` (0.526 USD/h) là giả định `[A]` trong `design.yaml`, mình chưa kiểm tra lại giá hiện tại.
- Không dùng nguồn code hay dữ liệu ngoài nào khác.
