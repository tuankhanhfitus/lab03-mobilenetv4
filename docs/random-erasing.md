# Lab 03 · Phần Nguyễn Tuấn Khanh (24127415)

## Thiết kế thí nghiệm

Thử nghiệm Random Erasing trên MobileNetV4-Conv-Small fine-tune cho Oxford-IIIT Pet (37 lớp). Hai mô hình khởi tạo từ cùng trọng số, dùng cùng tập train/validation/test và chọn checkpoint theo accuracy trên validation ảnh gốc. Random Erasing chỉ áp dụng khi huấn luyện bản cải tiến, sau tiền xử lý tensor; không thay đổi luồng ngẫu nhiên của các phép crop/lật chung.

- Random Erasing: xác suất 0,25; tỷ lệ diện tích 0,02–0,20; tỷ lệ cạnh 0,3–3,3; giá trị điền bằng 0 sau chuẩn hóa.
- Test: ảnh gốc và ảnh che 25% diện tích bằng vùng vuông 112 × 112 trên tensor 224 × 224. Vị trí xác định theo mask seed và chỉ số ảnh, giống nhau giữa hai mô hình.
- Seed huấn luyện, chia dữ liệu và tạo mặt nạ đều là 42; 5 epoch, batch size 32, AdamW (learning rate 0,0003, weight decay 0,01), cross-entropy.
- Split: 2.944 train, 736 validation, 3.669 test. Chi tiết tại [config.json](../results/random-erasing/seed42/config.json) và [split.csv](../results/random-erasing/seed42/split.csv).

## Chạy thử và tái lập

Chạy từ thư mục gốc bằng Python 3.10 trở lên. Lần đầu cần Internet để tải dữ liệu và trọng số. Mỗi lượt dùng thư mục đầu ra chưa tồn tại.

```bash
python -m pip install -r requirements.txt
python scripts/run_random_erasing.py --data data/pet --output runs/pet-smoke --variant both --smoke
python scripts/run_random_erasing.py --data data/pet --output runs/pet-comparison-seed42 --variant both --epochs 5 --batch-size 32 --seed 42 --split-seed 42 --mask-seed 42 --lr 0.0003 --threads 8
```

Trong Colab, thêm `!` trước mỗi lệnh shell. Lượt chính thức đã lưu sử dụng CPU; chạy trên GPU hoặc phiên bản thư viện khác có thể cho kết quả khác. Có thể chạy thêm seed hoặc mức che nếu muốn mở rộng nghiên cứu.

## Kết quả và phân tích

| Mô hình | Clean Top-1 | Clean Macro-F1 | Masked Top-1 | Masked Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline | 80,21% | 79,97% | 59,77% | 59,44% |
| Random Erasing | 79,01% | 78,61% | 64,40% | 64,16% |

Top-1 trên ảnh che tăng 4,63 điểm phần trăm, Macro-F1 tăng 4,72 điểm phần trăm; trên ảnh gốc Top-1 giảm 1,20 điểm phần trăm. Trong 3.669 ảnh bị che, 559 ảnh chỉ Random Erasing đúng và 389 ảnh chỉ baseline đúng. Phương pháp cải thiện kết quả tổng thể trong giao thức này nhưng không đảm bảo cải thiện từng ảnh.

Xem [phân tích lỗi và giới hạn](../reports/random-erasing.md) với ba trường hợp đại diện, bao gồm cả trường hợp bản cải tiến dự đoán sai trong khi baseline đúng.

## Đầu ra và kiểm chứng

- `config.json`: cấu hình thực nghiệm, danh sách chỉ số split, môi trường và quy trình đo trong `inference_benchmark`.
- `split.csv`: tên ảnh, nhãn và tập dữ liệu.
- `metrics.csv`: bốn hàng tương ứng hai mô hình và hai điều kiện test. Mỗi hàng có Top-1, Macro-F1, latency, Parameters, MACs và throughput.
- `predictions.csv`: nhãn thật và dự đoán từng ảnh; ghép theo `condition` và `test_index`.
- `training.csv`: log huấn luyện và lựa chọn checkpoint.
- `verification.json`: kết quả tính lại chỉ số và kiểm tra manifest test.
- Hai checkpoint `.pt` được tạo khi huấn luyện, không cần để kiểm chứng CSV đã lưu.

Kiểm tra kết quả đã công bố, không cần tải dataset hoặc training lại:

```bash
python -c "import json; from pathlib import Path; from scripts.check_results import check_pet; print(json.dumps(check_pet(Path('results/random-erasing/seed42')), indent=2))"
```

[Bằng chứng thực nghiệm](../results/random-erasing/seed42/) · [Paper MobileNetV4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php)

## Đo hiệu năng suy luận

- **Latency** (`latency_ms_per_image`) là thời gian trung bình của một forward với batch 1. **Throughput** (`throughput_images_per_sec`) là số ảnh xử lý mỗi giây theo batch. Phép đo dùng các batch đủ kích thước, tối đa bằng `--batch-size` và số ảnh benchmark.
- Mỗi điều kiện lấy tối đa 128 ảnh ở các vị trí cách đều trong tập test. Mỗi phép đo chạy 5 lượt khởi động và 3 lượt đo. Tensor được tiền xử lý và đưa lên thiết bị trước khi bấm giờ. Phạm vi đo là model forward, loại trừ đọc ảnh, tiền xử lý và tính chỉ số. Khi đo trên CUDA, mã đồng bộ thiết bị để tính đúng thời gian hoàn thành. Pha đo tách khỏi lượt chấm toàn bộ tập test và đảo thứ tự mô hình giữa hai điều kiện.
- **Parameters** đếm toàn bộ tham số của mô hình 37 lớp. **MACs** đếm phép nhân-tích lũy của `Conv2d` và `Linear` cho một ảnh 224 × 224. Hai bản dùng chung kiến trúc và kích thước ảnh, nên có cùng Parameters và MACs.
- Dùng `--from-run` với thư mục chứa `config.json` và checkpoint để chấm lại và đo hiệu năng trên máy của bạn. Đối chiếu `inference_benchmark.environment` khi so sánh kết quả từ các máy khác nhau. [Cấu hình lượt đo công bố](../results/random-erasing/seed42/config.json)
