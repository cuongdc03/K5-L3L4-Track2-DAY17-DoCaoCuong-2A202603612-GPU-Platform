# STACK · S1

Nguồn: `results/env.json` (Colab, 1× Tesla T4, 2 vCPU).

## Chuỗi tầng (phần cứng → framework)

| Tầng | Giá trị |
|---|---|
| GPU | Tesla T4, 15360 MiB, compute capability 7.5 (`sm_75`) |
| Driver | 580.82.07 |
| CUDA runtime (trong torch) | 13.0 |
| cuDNN | 92800 |
| PyTorch | 2.14.1+cu130 |
| Python | 3.13.16 |
| OS | Linux 6.6.159+ (x86_64), 2 CPU |

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi nằm ở tầng nào?

Lỗi nằm ở tầng CUDA Driver – Runtime compatibility, không phải tầng Python hay PyTorch API.

Luồng hoạt động:
1. PyTorch wheel được build với một phiên bản CUDA Runtime nhất định.
2. Khi chạy, CUDA Runtime cần giao tiếp với NVIDIA Driver.
3. Nếu driver quá cũ, không hỗ trợ CUDA Runtime mà wheel yêu cầu, quá trình khởi tạo CUDA có thể thất bại.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU của mình sẽ ra sao?

Nguyên nhân nằm ở tầng CUDA Kernel / GPU Architecture compatibility.

Giải thích:
- sm_90 là kiến trúc GPU Streaming Multiprocessor của NVIDIA Hopper (ví dụ H100).
- Khi build CUDA extension, compiler tạo machine code tương ứng với kiến trúc được chỉ định.
- Nếu GPU đích không tương thích với binary đó và không có PTX phù hợp để JIT compile, kernel không thể thực thi.
