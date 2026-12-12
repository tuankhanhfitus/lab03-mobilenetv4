# Baseline và benchmark độ phân giải · Lê Văn Quốc Khánh

## Checkpoint, split và tiền xử lý

Dùng `random-erasing/seed42/baseline/baseline.pt` trong [thư mục checkpoint của nhóm](https://drive.google.com/drive/folders/1rKfIGe59WNMX_9EmM_8iMgBHr-yXoISv?usp=sharing). Đây là MobileNetV4-Conv-Small đã fine-tune cho 37 lớp Oxford-IIIT Pet ở lượt so sánh cặp. SHA-256 phải khớp `6f282237a3e90e705cd742bcd7aa058c80284a490bc2805349e2c6827056539f` để script nạp trọng số.

Giữ split 2.944 train, 736 validation và 3.669 test chính thức. Thứ tự 37 nhãn nằm trong `classes` của cấu hình gốc, còn tên và nhãn từng ảnh nằm trong manifest. Với ảnh gốc ở 224 px, cạnh ngắn được resize về 256 bằng bicubic, center crop 224 × 224, đổi sang tensor RGB và chuẩn hóa bằng mean `(0.485, 0.456, 0.406)` và std `(0.229, 0.224, 0.225)`. [Cấu hình seed42](../results/random-erasing/seed42/config.json) · [Manifest](../results/random-erasing/seed42/split.csv)

## Chạy lại mốc 224 px

Chạy từ thư mục gốc sau khi cài [requirements.txt](../requirements.txt). Đặt checkpoint đã tải ở `runs/resolution-checkpoints/baseline.pt` hoặc sửa đường dẫn `--checkpoint`. `--data` trỏ đến thư mục chứa `oxford-iiit-pet`. Nếu dữ liệu chưa có, pipeline tải bộ Pet vào thư mục đã chỉ định. Mỗi lượt cần thư mục `--output` mới.

```bash
python scripts/benchmark_inference.py --checkpoint runs/resolution-checkpoints/baseline.pt --sizes 224 --threads 4 --data data/pet --output runs/resolution-baseline-224
```

`--data` bật phép chấm ảnh thật ở 224 px, batch 32 như lượt gốc. Script đối chiếu split, thứ tự nhãn và dự đoán từng ảnh với lượt seed42. Accuracy là số ảnh đoán đúng trên tổng ảnh test. Macro-F1 là trung bình F1 của 37 lớp. Phần chấm ảnh thật chạy sau phần đo hiệu năng.

| Input | Accuracy | Macro-F1 | Parameters | MACs/ảnh | Latency trung bình | P95 | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 × 224 | 80,21% (2.943/3.669) | 79,97% | 2.540.421 | 184.772.928 | 17,66 ms | 21,23 ms | 56,61 ảnh/s |

Mốc trên dùng AMD Ryzen 7 PRO 4750U, PyTorch 2.8.0+cpu và 4 luồng. Cả 3.669 dự đoán trùng lượt seed42 đã lưu. [CSV](../results/resolution/baseline-224/metrics.csv) · [Thời gian thô](../results/resolution/baseline-224/timings.csv) · [Đối chiếu dự đoán](../results/resolution/baseline-224/verification.json)

## Dùng chung cho 224, 192, 160 và 128 px

```bash
python scripts/benchmark_inference.py --checkpoint runs/resolution-checkpoints/baseline.pt --sizes 224 192 160 128 --threads 4 --output runs/resolution-benchmark
```

- Chạy cả bốn kích thước trong cùng lượt trên cùng CPU, FP32, batch 1 và 4 luồng PyTorch. Mỗi kích thước dùng một tensor RGB cố định, 20 forward khởi động và 100 forward bấm giờ mỗi vòng. Đo 3 vòng và đảo thứ tự kích thước ở vòng thứ hai. Phạm vi đo là forward trong `eval()` và `inference_mode()`, loại trừ đọc ảnh và tiền xử lý.
- Latency trung bình và P95 tính từ thời gian từng forward. Throughput bằng tổng số ảnh chia tổng giây đo ở cùng batch 1. Parameters đếm toàn bộ phần tử tham số. MACs đếm phép nhân-tích lũy trong `Conv2d` và `Linear`, dùng kích thước output thực tế cho mỗi độ phân giải.
- Khi ghép bảng của Khanh, lấy cả dòng tốc độ 224 px từ lượt đo bốn kích thước. Lượt đo batch 1 này dùng giao thức riêng của thí nghiệm độ phân giải. Kết quả Random Erasing nằm trong thí nghiệm sức chịu che khuất với giao thức tốc độ khác.
- Lệnh đo bằng tensor chỉ điền phần hiệu năng. Với phần đánh giá ảnh thật ở 192, 160 và 128 px, giữ nguyên split và nhãn. Dùng validation để chọn, ghi lại resize và center crop ở từng kích thước, rồi báo cáo kết quả test theo cấu hình đã chọn.

| Tệp đầu ra | Nội dung |
| --- | --- |
| `metrics.csv` | Bảng theo kích thước. Cột chất lượng có giá trị cho 224 px khi truyền `--data`. |
| `timings.csv` | Thời gian forward thô theo kích thước, vòng và lần lặp, đơn vị nanosecond. |
| `config.json` | Môi trường, số luồng, thứ tự chạy, SHA-256 và tham chiếu split/tiền xử lý. |
| `verification.json` | Đối chiếu split và số dự đoán khác với baseline gốc khi chạy `--data`. |

Kết quả và log của mốc bàn giao nằm trong [results/resolution/baseline-224](../results/resolution/baseline-224/). Số đo tốc độ đại diện cho CPU và cấu hình trong lượt chạy đó.
