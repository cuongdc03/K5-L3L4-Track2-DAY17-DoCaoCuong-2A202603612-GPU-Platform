# OPTIMISE · S1

Mỗi tag: nút thắt mình thấy → mình đổi gì → số trước/sau → vì sao.
Ghi nút thắt **trước** khi sửa code. Phần chẩn đoán và giải thích tự viết.
Số đo lấy từ `results/s1/bench_<tag>.json`; commit tương ứng ở `git log`.

## Bảng số đo (train img/s · infer img/s · infer p95 ms · loss tail · agreement)

| Tag | Train img/s | Epoch s | Infer img/s | p50 ms | p95 ms | Loss tail | Agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 725 | 13.8 | 1791 | 3.45 | 4.18 | 1.880 | 1.000 |
| gpu-preproc | 1071 | 9.3 | 3071 | 3.44 | 12.16 | 1.873 | 0.997 |
| workers-pin | 961 | 10.4 | 2496 | 5.12 | 6.47 | 1.889 | 0.997 |
| batch-64 | 2366 | 4.2 | 4152 | 3.37 | 3.57 | 1.626 | 0.999 |
| amp | 3012 | 3.3 | 4080 | 3.42 | 3.72 | 1.706 | 0.998 |

Profile baseline: chờ dữ liệu 8.5 ms/step, move+compute 22.2 ms/step; Self CPU 1.372 s, Self CUDA 499 ms.

## Baseline (chẩn đoán trước khi sửa)

- Nút thắt mình thấy:
- Bằng chứng (dòng nào trong profile):

## gpu-preproc

- Nút thắt:
- Đổi gì:
- Số trước/sau:
- Vì sao (gồm: vì sao p95 tăng mà p50 không đổi?):

## workers-pin · thay đổi KHÔNG giúp ích

- Nút thắt mình nghĩ nó giải quyết:
- Đổi gì (lưu ý: gộp ba thay đổi trong một tag):
- Số trước/sau:
- Vì sao không giúp:

## batch-64

- Nút thắt:
- Đổi gì:
- Số trước/sau:
- Vì sao (gồm: vì sao không kết luận "loss thấp hơn = học tốt hơn"?):

## amp

- Nút thắt:
- Đổi gì:
- Số trước/sau:
- Vì sao (gồm: vì sao chỉ +27%?):

## Tag được export

`amp` → `results/s1.json`. Lý do chọn:
