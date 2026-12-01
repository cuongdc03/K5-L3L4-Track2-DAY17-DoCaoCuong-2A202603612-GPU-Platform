# OPTIMISE · S1

Mỗi tag: nút thắt mình thấy → mình đổi gì → số trước/sau → vì sao.
Số đo lấy từ `results/s1/bench_<tag>.json`; commit tương ứng ở `git log`.

## Bảng số đo

| Tag | Train img/s | Epoch s | Infer img/s | p50 ms | p95 ms | Loss tail | Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 725 | 13.8 | 1791 | 3.45 | 4.18 | 1.880 | 1.000 |
| gpu-preproc | 1071 | 9.3 | 3071 | 3.44 | 12.16 | 1.873 | 0.997 |
| workers-pin | 961 | 10.4 | 2496 | 5.12 | 6.47 | 1.889 | 0.997 |
| batch-64 | 2366 | 4.2 | 4152 | 3.37 | 3.57 | 1.626 | 0.999 |
| amp | 3012 | 3.3 | 4080 | 3.42 | 3.72 | 1.706 | 0.998 |

## Baseline (chẩn đoán trước khi sửa)

- **Nút thắt mình thấy:** GPU đang bị chờ dữ liệu từ CPU (Data Loading / Preprocessing bottleneck), chưa được tận dụng hết công suất.
- **Bằng chứng (dòng nào trong profile):**
  - CPU mất 1.37 s trong khi CUDA chỉ mất khoảng 0.5 s.
  - Thời gian CPU cao hơn đáng kể so với thời gian thực thi CUDA, cho thấy CPU là bên tốn nhiều thời gian hơn GPU.
  - Mỗi step mất 8.5 ms để chờ batch tiếp theo và 22.2 ms cho move+compute: chờ dữ liệu chiếm khoảng 28% thời gian step, đây là phần có thể tránh được.

## gpu-preproc

- **Nút thắt:** CPU preprocessing làm chậm quá trình cung cấp dữ liệu cho GPU.
- **Đổi gì:**
  - Chuyển các thao tác preprocessing từ CPU sang GPU.
  - Thực hiện resize, normalize và các phép biến đổi tensor trực tiếp trên GPU.
  - Giảm chi phí truyền dữ liệu và xử lý tuần tự trên CPU.
- **Số trước/sau:**
  - Train: 725 → 1071 img/s (epoch 13.8 → 9.3 s).
  - Infer: 1791 → 3071 img/s; p50 3.45 → 3.44 ms; p95 4.18 → 12.16 ms.
- **Vì sao:**
  - GPU có thể xử lý preprocessing song song với số lượng lớn dữ liệu, tận dụng tài nguyên GPU tốt hơn.
  - Giảm thời gian CPU phải chuẩn bị từng batch trước khi đưa vào model.
  - p95 tăng nhưng p50 không đổi vì phần lớn batch vẫn có latency ổn định, trong khi một số batch bị chậm đột biến. Dữ kiện: các batch chậm nằm thành cụm ở batch 88–95 (cao nhất 24.4 ms), mọi batch đều 16 ảnh, và p95 trở về 3.57 ms ở lượt batch-64 dù code infer không đổi. Nguyên nhân (giả thuyết, chưa chứng minh): contention hoặc đồng bộ GPU tạm thời. p95 phản ánh nhóm trường hợp chậm ở tail, không đại diện cho batch thông thường.

## workers-pin · thay đổi KHÔNG giúp ích

- **Nút thắt mình nghĩ nó giải quyết:** Data Loading bottleneck, CPU không cung cấp dữ liệu đủ nhanh cho GPU.
- **Đổi gì (gộp ba thay đổi trong một tag):**
  - Tăng số lượng DataLoader workers (`NUM_WORKERS` 0 → 2).
  - Bật `pin_memory=True` cho cả hai loader.
  - Bật `non_blocking=True` khi chuyển `x, y` sang device ở train.
- **Số trước/sau:**
  - Train: 1071 → 961 img/s (epoch 9.3 → 10.4 s).
  - Infer: 3071 → 2496 img/s; p50 3.44 → 5.12 ms; p95 12.16 → 6.47 ms.
- **Vì sao không giúp:**
  - Colab chỉ có 2 CPU và dataset sau gpu-preproc chỉ cắt mảng uint8, nên chi phí khởi tạo và giao tiếp giữa các worker có thể lớn hơn lợi ích của việc parallelize. (câu này nối lại phần bị mất khi dán, bạn kiểm tra lại)
  - `pin_memory` cũng có overhead và không mang lại nhiều lợi ích nếu dữ liệu đã được xử lý trực tiếp trên GPU.
  - Do gộp ba thay đổi trong một tag, mình không biết thay đổi nào gây chậm.
  - Bài học: tăng workers không đồng nghĩa với tăng throughput; cần đo bottleneck trước khi tối ưu.

## batch-64

- **Nút thắt:** GPU chưa được tận dụng hiệu quả do batch size nhỏ, dẫn đến nhiều lần launch kernel và overhead trên mỗi step.
- **Đổi gì:**
  - Tăng batch size lên 64.
  - Giảm số lần cập nhật batch trong mỗi epoch.
- **Số trước/sau:**
  - Batch size: 16 → 64.
  - Số steps mỗi epoch: 625 → 157.
  - Train: 1071 → 2366 img/s (epoch 9.3 → 4.2 s). Loss tail 1.873 → 1.626.
- **Vì sao:**
  - Batch lớn giúp GPU xử lý nhiều samples trong một lần thực thi, tăng parallelism và tận dụng tốt hơn khả năng tính toán của GPU.
  - Giảm số steps giúp giảm overhead từ Python, DataLoader, kernel launch và optimizer.
  - Mặc dù mỗi step có thể lâu hơn, tổng thời gian xử lý một epoch vẫn giảm.
  - Không thể kết luận "loss thấp hơn = học tốt hơn" vì loss còn phụ thuộc vào batch size, số lần optimizer update, learning rate và quá trình hội tụ. Cần so sánh validation loss, accuracy và các metric trên cùng điều kiện đánh giá.

## amp

- **Nút thắt:** Chi phí tính toán và memory bandwidth của model vẫn còn có thể tối ưu.
- **Đổi gì:**
  - Bật Automatic Mixed Precision (`torch.autocast` FP16 + `GradScaler`) cho train.
  - Sử dụng các phép tính FP16 ở những operation phù hợp.
  - Giữ một số phép tính nhạy cảm về numerical stability ở FP32.
  - Tận dụng Tensor Cores trên GPU NVIDIA (T4).
- **Số trước/sau:**
  - Train: 2366 → 3012 img/s (+27%), epoch 4.2 → 3.3 s.
  - Loss tail 1.626 → 1.706 (vẫn thấp hơn baseline 1.880).
- **Vì sao chỉ +27%:**
  - AMP không chuyển toàn bộ phép tính sang FP16.
  - Một số operation vẫn phải chạy FP32 để đảm bảo numerical stability.
  - Training còn chịu ảnh hưởng từ memory access, data movement, kernel launch và các overhead khác.
  - Batch size 64 đã giúp GPU tận dụng tài nguyên tốt hơn, nên phần dư địa tăng tốc từ AMP không còn lớn như khi batch size nhỏ (suy luận, chưa đo).
  - Tensor Cores chỉ tăng tốc những operation phù hợp, không phải toàn bộ pipeline.
  - Vì vậy, AMP mang lại mức tăng 27% thay vì gấp đôi.

## infer-fp16

- **Nút thắt:** Inference vẫn còn dư địa tối ưu về thời gian thực thi và memory bandwidth. Các phép tính FP32 sử dụng nhiều bộ nhớ hơn và chưa tận dụng tối đa khả năng xử lý Tensor Cores của GPU. Bằng chứng: sau amp, infer mới đạt 2.32× so với baseline (4080 / 1791 img/s), chưa tới ngưỡng 3.0× của `grade`, và phần infer chưa có tối ưu riêng nào (amp chỉ đổi train).

- **Đổi gì:**
  - Chuyển inference sang FP16 (`model.half()` và input `.half()`) để giảm kích thước dữ liệu và tận dụng mixed-precision hardware.
  - Sử dụng `channels_last` (NHWC memory format) thay cho memory format mặc định NCHW để tối ưu layout dữ liệu cho các phép convolution trên GPU.
  - Hai thay đổi FP16 và `channels_last` được gộp chung trong một tag `infer-fp16`.

- **Số trước/sau** (trước = amp, sau = infer-fp16, cùng workload batch 16):
  - Throughput: 4080 → 4754 img/s (+17%); so với baseline 1791 → 4754 img/s (2.65×).
  - p50: 3.42 → 2.77 ms. p95: 3.72 → 4.19 ms (tăng nhẹ).
  - Cold start: 0.20 → 0.29 s (tăng).
  - Agreement: 0.9975 → 0.9975 (≥ 0.98).
  - Memory usage không được đo trong bench này.

- **Vì sao:**
  - FP16 giảm lượng dữ liệu cần đọc/ghi, đồng thời có thể tận dụng Tensor Cores để tăng tốc phép toán.
  - `channels_last` giúp GPU xử lý convolution hiệu quả hơn nhờ memory access pattern phù hợp.
  - Kết hợp hai thay đổi cải thiện throughput và p50, nhưng p95 và cold start tăng nhẹ.
  - Tuy nhiên, do FP16 và channels_last được gộp trong cùng một tag nên không thể kết luận chính xác mức tăng đến từ riêng FP16 hay channels_last.
  - Đây là tối ưu inference. Train img/s trong lượt này tăng từ 3012 lên 3264 dù không đổi code train, đó là nhiễu giữa các lần chạy, không được quy cho thay đổi này.

## Tag được export

`infer-fp16` → `results/s1.json`

**Lý do chọn:**
- Infer throughput cao nhất trong các lượt (4754 img/s, 2.65× baseline); train vẫn ở mức ~3000 img/s (4.50× baseline) với loss không tệ hơn baseline.
- Agreement 0.9975 nên fp16 không làm đổi dự đoán đáng kể so với tham chiếu fp32.
- Giới hạn: chưa tách riêng được đóng góp của FP16 và channels_last; `T_cold` chuyển sang S2/S3 là 0.294 s (tăng so với 0.198 s của amp).
- `workers-pin` không giúp ích và đã được hoàn tác, nên không nằm trong cấu hình export.
