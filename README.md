# Lab 03 · MobileNetV4

Nhóm tái lập một kết quả của MobileNetV4-Conv-Small, đánh giá trên Oxford-IIIT Pet và chọn Option 2 để kiểm tra Random Erasing có giúp mô hình phân loại tốt hơn khi ảnh bị che một phần hay không.

[Paper MobileNetV4 — ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php)

## Phân công

| Thành viên | Công việc | Nơi làm và đầu ra |
|---|---|---|
| **Phát Dương** | Phân tích paper, UIB, Mobile MQA, vẽ sơ đồ Conv-Small, chọn kết quả tái lập | [docs/paper-notes.md](docs/paper-notes.md). Bàn giao cấu hình tham chiếu cho Khánh Lê. |
| **Khánh Lê** | Dựng pipeline, tái lập kết quả paper hoặc đánh giá tương đương, chuẩn bị split Oxford-IIIT Pet và baseline | Thêm mã vào `src/`, cập nhật [docs/baseline.md](docs/baseline.md). Bàn giao cấu hình, split, checkpoint và log. |
| **Khanh Nguyen** | Thêm Random Erasing, so sánh hai mô hình trên ảnh gốc và ảnh bị che, phân tích lỗi và tổng hợp video | [scripts/run_random_erasing.py](scripts/run_random_erasing.py), [docs/random-erasing.md](docs/random-erasing.md) và phần Results and Discussion. |

## Cấu trúc

```text
lab03-mobilenetv4/
├── README.md
├── requirements.txt
├── .gitignore
├── src/                      # Module dùng chung
├── scripts/
│   └── run_random_erasing.py # Lệnh chạy thí nghiệm
├── configs/                  # Cấu hình và cách ghi lại split
├── docs/                     # Ghi chú của từng thành viên
├── results/                  # Bảng và hình từ các lượt chạy
└── reports/                  # Checklist và nội dung báo cáo
```

## Chạy mã hiện có

Từ thư mục gốc, trên Python 3.10+ hoặc Colab có GPU:

```bash
python -m pip install -r requirements.txt
python scripts/run_random_erasing.py --output runs/pet-seed42 --epochs 5 --seed 42
```

Colab cần thêm `!` trước mỗi lệnh nếu chạy trong một ô notebook. Lần đầu cần Internet để tải dataset và trọng số. Có thể dùng `--epochs 1` với tên output khác để kiểm tra một lượt huấn luyện.

Script độc lập chạy hai biến thể trên Oxford-IIIT Pet. Kết quả nằm trong `runs/pet-seed42/` gồm cấu hình và split, bảng chỉ số, dự đoán từng ảnh và checkpoint. Phần tái lập kết quả paper do Khánh Lê bổ sung riêng. Khi pipeline chung sẵn sàng, dùng cùng split, checkpoint khởi tạo và cấu hình để chạy lại cả hai biến thể.

## Làm việc nhóm

1. Phát Dương gửi kết quả paper cần đối chiếu và giao thức đánh giá.
2. Khánh Lê chốt split, seed, cấu hình và bàn giao baseline. Khanh Nguyen có thể chuẩn bị cách tạo ảnh bị che trong lúc chờ.
3. Khanh Nguyen chạy so sánh, cập nhật số liệu thật và chọn ví dụ sai. Cả nhóm đối chiếu số liệu với log, hoàn thiện báo cáo và video.
4. Mỗi người làm trên nhánh riêng và mở pull request vào `main`. Ghi cách chạy và nguồn dữ liệu trong tài liệu liên quan. Chia sẻ dataset, checkpoint lớn hoặc log thô qua đường dẫn ngoài khi cần.

Sau khi chạy, đưa bảng kết quả chọn lọc vào [results/](results/), ghi cấu hình theo [configs/](configs/) và điền [báo cáo Random Erasing](reports/random-erasing.md).

Xem [checklist báo cáo và video](reports/README.md).
