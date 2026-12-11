# Lab 03 · MobileNetV4

Nhóm đánh giá MobileNetV4-Conv-Small theo giao thức đối chiếu với paper, fine-tune trên Oxford-IIIT Pet và chọn Option 2 để kiểm tra Random Erasing có giúp mô hình phân loại tốt hơn khi ảnh bị che một phần hay không.

[Paper MobileNetV4 — ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php)

[Báo cáo IEEE](reports/ieee/Lab03_MobileNetV4_IEEE.pdf) · [Video demo](video/Lab03_MobileNetV4_Demo.mp4)

## Phân công

| Thành viên | MSSV | Công việc | Nơi làm và đầu ra |
|---|---|---|---|
| **Dương Châu Phát** | 24127480 | Phân tích paper, UIB, Mobile MQA, vẽ sơ đồ Conv-Small, chọn kết quả tái lập | [docs/paper-notes.md](docs/paper-notes.md). Bàn giao cấu hình tham chiếu cho Lê Văn Quốc Khánh (24127418). |
| **Lê Văn Quốc Khánh** | 24127418 | Dựng pipeline, đánh giá checkpoint theo giao thức đối chiếu, chuẩn bị split Oxford-IIIT Pet và baseline | [docs/baseline.md](docs/baseline.md) ghi kết quả, cấu hình, split, checkpoint và log. |
| **Nguyễn Tuấn Khanh** | 24127415 | Thêm Random Erasing, so sánh hai mô hình trên ảnh gốc và ảnh bị che, phân tích lỗi và tổng hợp video | [scripts/run_random_erasing.py](scripts/run_random_erasing.py), [docs/random-erasing.md](docs/random-erasing.md) và phần Results and Discussion. |

## Cấu trúc

```text
lab03-mobilenetv4/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── eval_imagenet.py      # Đánh giá checkpoint có 1.000 lớp
│   ├── run_random_erasing.py # Baseline và Random Erasing, chung pipeline Pet
│   └── check_results.py      # Tính lại chỉ số từ dự đoán và kiểm tra split
├── configs/                  # Cấu hình và cách ghi lại split
├── docs/                     # Ghi chú của từng thành viên
├── results/                  # Bảng và hình từ các lượt chạy
└── reports/                  # Checklist và nội dung báo cáo
```

## Chạy thí nghiệm

Chạy từ thư mục gốc bằng Python 3.10+ hoặc trong Colab có GPU.

```bash
python -m pip install -r requirements.txt
python scripts/run_random_erasing.py --data data/pet --output runs/pet-baseline --variant baseline --seed 42 --split-seed 42 --mask-seed 42
```

Lần đầu cần Internet để tải Oxford-IIIT Pet và checkpoint tham chiếu. Dùng `--smoke` và thư mục đầu ra khác để chạy một epoch trên tập con đủ 37 lớp. Khi ghép thí nghiệm Random Erasing, dùng `--variant both` cùng checkpoint, tham số và hai seed split/mặt nạ.

Tải archive `imagenetv2-matched-frequency.tar.gz` và giải nén vào `data/imagenetv2` trước khi chạy lệnh đánh giá. [Nguồn ImageNetV2 MatchedFrequency](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c)

```bash
python scripts/eval_imagenet.py --dataset imagenetv2 --data data/imagenetv2/imagenetv2-matched-frequency-format-val --output runs/imagenetv2
python scripts/check_results.py --imagenet runs/imagenetv2 --pet runs/pet-baseline
```

Nếu có ImageNet-1K validation chính thức đã sắp theo thư mục WordNet synset, dùng `--dataset imagenet1k --data <validation-root>`. Nếu chạy trong ô Colab, thêm `!` trước mỗi lệnh. Kết quả và hướng dẫn đánh giá lại checkpoint ở [docs/baseline.md](docs/baseline.md).

## Làm việc nhóm

1. Dương Châu Phát (24127480) gửi kết quả paper cần đối chiếu và giao thức đánh giá.
2. Lê Văn Quốc Khánh (24127418) chốt split, seed, cấu hình và bàn giao baseline. Nguyễn Tuấn Khanh (24127415) có thể chuẩn bị cách tạo ảnh bị che trong lúc chờ.
3. Nguyễn Tuấn Khanh (24127415) chạy so sánh, cập nhật số liệu thật và chọn ví dụ sai. Cả nhóm đối chiếu số liệu với log, hoàn thiện báo cáo và video.
4. Mỗi người làm trên nhánh riêng và mở pull request vào `main`. Ghi cách chạy và nguồn dữ liệu trong tài liệu liên quan. Chia sẻ dataset, checkpoint lớn hoặc log thô qua đường dẫn ngoài khi cần.

Sau khi chạy, đưa bảng kết quả chọn lọc vào [results/](results/), ghi cấu hình theo [configs/](configs/) và điền [báo cáo Random Erasing](reports/random-erasing.md).

Xem [checklist báo cáo và video](reports/README.md).
