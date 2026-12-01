# FINDINGS · S2

Nguồn số liệu: `submission/s2/predictions.yaml` (commit `c974638`, trước khi đo),
`results/s2/matrix.json` (n = 8 worker), `results/s2/scale_w1_processes.json`.

## 1. Dự đoán so với số đo

Ô đoán sai nhiều nhất là **W3 remote call – async**: dự đoán `1.0x`, thực tế `7.56x`, chênh lệch `6.56x`.

| Workload | Cách chạy | Dự đoán | Đo | Giải thích |
|---|---|---:|---:|---|
| W1 route cost (Python thuần) | threads | 0.5 | 0.98 | Gần như không tăng tốc (`0.98x`) vì Python thuần bị giới hạn bởi GIL khi chạy CPU-bound. |
| W1 route cost (Python thuần) | processes | 6.0 | 2.40 | Tăng tốc `2.40x` nhờ nhiều process có thể chạy trên các CPU core khác nhau. Tuy nhiên, kết quả thấp hơn dự đoán `6.0x` do overhead tạo process, truyền dữ liệu và giới hạn tài nguyên. |
| W1 route cost (Python thuần) | async | 1.0 | 0.96 | Không phù hợp với CPU-bound. Async không tạo thêm năng lực tính toán nên kết quả chỉ đạt `0.96x`. |
| W2 checksum (sha256, C) | threads | 7.0 | 5.85 | Đạt `5.85x` vì SHA-256 được thực thi trong thư viện C và có thể giải phóng GIL, cho phép nhiều thread thực thi song song. Thấp hơn dự đoán `7.0x` do overhead và giới hạn tài nguyên. |
| W2 checksum (sha256, C) | processes | 1.0 | 2.87 | Đạt `2.87x`, tốt hơn dự đoán `1.0x`. Mỗi process có thể xử lý độc lập, nhưng overhead tạo process và truyền dữ liệu khiến hiệu quả thấp hơn threads. |
| W2 checksum (sha256, C) | async | 4.0 | 1.02 | Chỉ đạt `1.02x` vì checksum là tác vụ CPU-bound, không phải I/O-bound. Async không giúp tăng tốc đáng kể. |
| W3 remote call (IO 60 ms) | threads | 6.0 | 6.60 | Đạt `6.60x` vì nhiều thread có thể chờ network I/O đồng thời, tận dụng thời gian chờ của nhau. |
| W3 remote call (IO 60 ms) | processes | 4.0 | 6.34 | Đạt `6.34x`, nhưng phải chịu thêm overhead quản lý process. |
| W3 remote call (IO 60 ms) | async | 1.0 | 7.56 | Đạt `7.56x`, tốt nhất trong workload này vì event loop có thể quản lý nhiều request I/O đồng thời mà không cần tạo thread hoặc process riêng cho mỗi request. |

**Điều mình hiểu sai nhiều nhất:**

Mình đã đánh giá thấp khả năng của async đối với workload I/O-bound. Mình từng nghĩ async chỉ giúp tổ chức code bất đồng bộ chứ không cải thiện throughput đáng kể. Thực tế, khi một request đang chờ network response, event loop có thể chuyển sang xử lý request khác. Vì vậy, async tận dụng tốt thời gian chờ I/O và đạt speed-up cao nhất ở W3.

Ngoài ra, mình cũng đánh giá thấp threads ở W2. Dù Python có GIL, các thư viện native viết bằng C như SHA-256 có thể giải phóng GIL trong quá trình tính toán, cho phép threads tận dụng nhiều CPU core.

---

## 2. Scaling W1 · processes và định luật Amdahl

Công thức:

$$S(n) = \frac{1}{s + \frac{1-s}{n}}$$

| n | Thời gian (s) | S(n) | Hiệu suất S(n)/n | s tính từ điểm này |
|---|---:|---:|---:|---:|
| 1 | 1.35 | 1.00 | 100% | 0.000 |
| 2 | 0.71 | 1.91 | 95% | 0.047 |
| 4 | 0.41 | 3.29 | 82% | 0.072 |
| 8 | 0.40 | 3.40 | 43% | 0.193 |

### Giá trị s mình chọn và cách mình tính

Chọn `s ≈ 0.07`, dựa trên điểm đo tại `n = 4`.

Từ công thức Amdahl:

$$s = \frac{\frac{1}{S(n)}-\frac{1}{n}}{1-\frac{1}{n}}$$

Với `n = 4`, `S(4) = 3.29`:

$$s = \frac{\frac{1}{3.29}-\frac{1}{4}}{1-\frac{1}{4}} \approx 0.072$$

### s nói gì về phần không song song được của W1?

`s ≈ 0.07` nghĩa là mô hình ước lượng khoảng 7% thời gian thực thi thuộc phần không thể song song hóa, còn khoảng 93% có thể song song hóa.

Tuy nhiên, đây chỉ là ước lượng từ benchmark. Giá trị s tính từ các điểm đo khác nhau không giống nhau vì overhead và giới hạn tài nguyên thực tế không được mô hình Amdahl cơ bản phản ánh đầy đủ.

### Vì sao S(8) gần bằng S(4)?

- Từ 4 lên 8 workers, thời gian chỉ giảm từ `0.41s` xuống `0.40s`.
- Hiệu suất song song giảm từ `82%` xuống `43%`.
- Điều này cho thấy workload đã gần đạt giới hạn tài nguyên của môi trường chạy.
- Tăng worker làm tăng overhead quản lý process, scheduling và trao đổi dữ liệu, trong khi lượng công việc hữu ích không tăng tương ứng.

Vì vậy, tăng gấp đôi worker không đồng nghĩa với tăng gấp đôi throughput. Với workload này, 4 workers đã gần đạt mức hiệu quả tối đa trong môi trường benchmark.

---

## 3. Policy autoscale: CPU so với queue

Số liệu từ cùng một lần chạy: trace seed 1782, `T_cold` = 0.294 s (từ `results/s1.json`), mô phỏng `sim.py`.

### So sánh bằng số

Cần lấy các chỉ số từ:

- `results/s2/autoscale_cpu_sim.json`
- `results/s2/autoscale_queue_sim.json`

| Chỉ số | CPU-based policy | Queue-based policy |
|---|---:|---:|
| p95 wait | 160 s | 1 s |
| Tỉ lệ vi phạm SLO (2 s) | 95.1% | 0% |
| Worker-seconds | 243 | 560 |
| Chi phí (worker-seconds + 0.2 × giây trễ quá SLO) | 31,073.8 | 560.0 |
| Số lần đổi quy mô | 0 | 4 |

### Vì sao policy CPU phản ứng chậm khi hàng đợi dài?

CPU-based autoscaling sử dụng mức sử dụng CPU làm tín hiệu để quyết định tăng hoặc giảm worker.

Tuy nhiên, hàng đợi có thể tăng nhanh ngay cả khi CPU chưa đạt ngưỡng kích hoạt autoscaling. Ví dụ, các worker đang chờ network I/O hoặc xử lý những tác vụ không tiêu tốn nhiều CPU. Khi đó, queue đã dài nhưng CPU utilization vẫn thấp.

Queue-based autoscaling phản ứng trực tiếp với số lượng công việc đang chờ xử lý. Vì vậy, nó có thể phát hiện tình trạng backlog sớm hơn và tăng worker trước khi thời gian chờ của request tăng quá cao.

Tuy nhiên, tăng worker quá mức cũng có thể làm tăng worker-seconds và chi phí. Cần so sánh p95 wait, worker-seconds và chi phí thực tế để lựa chọn policy phù hợp.
