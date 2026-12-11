# Lab 03 · MobileNetV4

Nhóm đánh giá MobileNetV4-Conv-Small theo giao thức đối chiếu với paper, fine-tune trên Oxford-IIIT Pet và chọn Option 2 để kiểm tra Random Erasing có giúp mô hình phân loại tốt hơn khi ảnh bị che một phần hay không.

[Paper MobileNetV4 — ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php)

[Báo cáo IEEE](reports/ieee/Lab03_MobileNetV4_IEEE.pdf) · [Video demo](video/Lab03_MobileNetV4_Demo.mp4)

## Thành viên và đóng góp

| Thành viên | MSSV | Công việc | Nơi làm và đầu ra |
|---|---|---|---|
| **Dương Châu Phát** | 24127480 | Phân tích paper, UIB, Mobile MQA, vẽ sơ đồ Conv-Small, chọn kết quả tái lập | [docs/paper-notes.md](docs/paper-notes.md). Cấu hình tham chiếu dùng cho đánh giá checkpoint. |
| **Lê Văn Quốc Khánh** | 24127418 | Dựng pipeline, đánh giá checkpoint theo giao thức đối chiếu, chuẩn bị split Oxford-IIIT Pet và baseline | [docs/baseline.md](docs/baseline.md) ghi kết quả, cấu hình, split, checkpoint và log. |
| **Nguyễn Tuấn Khanh** | 24127415 | Thêm Random Erasing, so sánh hai mô hình trên ảnh gốc và ảnh bị che, phân tích lỗi và tổng hợp video | [scripts/run_random_erasing.py](scripts/run_random_erasing.py), [docs/random-erasing.md](docs/random-erasing.md) và [báo cáo kết quả](reports/random-erasing.md). |

## Kết quả thực nghiệm

**ImageNetV2 MatchedFrequency:** MobileNetV4-Conv-Small đạt Top-1 **60,96% (6.096/10.000)**. Đây là đánh giá tương đương với checkpoint công khai, không phải tái lập chính xác kết quả 73,8% trên ImageNet-1K của paper vì hai tập dữ liệu khác nhau.

**Oxford-IIIT Pet:** 37 lớp; 2.944 ảnh train, 736 ảnh validation, 3.669 ảnh test. Bảng dưới lấy từ cùng lượt so sánh `seed42`, không trộn với baseline chạy riêng.

| Mô hình | Clean Top-1 | Clean Macro-F1 | Masked Top-1 | Masked Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline | 80,21% | 79,97% | 59,77% | 59,44% |
| Random Erasing | 79,01% | 78,61% | 64,40% | 64,16% |
| Chênh lệch (điểm phần trăm) | −1,20 | −1,36 | +4,63 | +4,72 |

Random Erasing cải thiện khả năng chịu che khuất trong giao thức che 25% diện tích nhưng làm giảm nhẹ độ chính xác trên ảnh gốc. Kết luận chỉ áp dụng cho một seed, một mức che tổng hợp và dataset đã đánh giá.

[Kết quả chi tiết và phân tích lỗi](reports/random-erasing.md) · [Dữ liệu thực nghiệm](results/README.md) · [Kiểm chứng kết quả](results/random-erasing/seed42/verification.json)

## Cấu trúc

```text
lab03-mobilenetv4/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── eval_imagenet.py      # Đánh giá checkpoint có 1.000 lớp
│   ├── run_random_erasing.py # Baseline và Random Erasing, chung pipeline Pet
│   ├── check_results.py      # Tính lại chỉ số từ dự đoán và kiểm tra split
│   └── lab_utils.py          # Nạp checkpoint và tiện ích dùng chung
├── configs/                  # Cấu hình và cách ghi lại split
├── docs/                     # Ghi chú của từng thành viên
├── results/                  # Bảng và hình từ các lượt chạy
├── reports/                  # Báo cáo và tài liệu IEEE
└── video/                    # Video demo
```

## Cài đặt và chạy thí nghiệm

Chạy từ thư mục gốc bằng Python 3.10 trở lên (nên dùng Python 3.11 cho môi trường mới). Lần đầu cần Internet để cài thư viện, tải dữ liệu và checkpoint. Chọn thư mục đầu ra chưa tồn tại cho mỗi lần chạy.

```bash
python -m pip install -r requirements.txt
```

### 1. Kiểm chứng kết quả Random Erasing đã lưu (không cần training)

```bash
python -c "import json; from pathlib import Path; from scripts.check_results import check_pet; print(json.dumps(check_pet(Path('results/random-erasing/seed42')), indent=2))"
```

Lệnh tính lại Top-1, Macro-F1, kiểm tra tính nhất quán của các mẫu test với `split.csv` và báo cáo chênh lệch giữa hai mô hình. Kết quả đã lưu tại [verification.json](results/random-erasing/seed42/verification.json). Không cần tải dataset hoặc checkpoint để thực hiện bước này.

### 2. Chạy thử và tái lập thí nghiệm Pet

```bash
python scripts/run_random_erasing.py --data data/pet --output runs/pet-smoke --variant both --smoke
python scripts/run_random_erasing.py --data data/pet --output runs/pet-comparison-seed42 --variant both --epochs 5 --batch-size 32 --seed 42 --split-seed 42 --mask-seed 42 --lr 0.0003 --threads 8
```

Lệnh `--smoke` chỉ dùng kiểm tra pipeline trên tập con đủ 37 lớp, không dùng làm kết quả báo cáo. Để huấn luyện riêng baseline, chọn `--variant baseline` và thư mục đầu ra khác. Cả hai mô hình trong lượt chạy cặp sử dụng cùng trọng số khởi tạo, split và giao thức đánh giá.

### 3. Đánh giá ImageNetV2

Tải archive `imagenetv2-matched-frequency.tar.gz` từ [nguồn ImageNetV2 MatchedFrequency](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c) và giải nén vào `data/imagenetv2` trước khi chạy:

```bash
python scripts/eval_imagenet.py --dataset imagenetv2 --data data/imagenetv2/imagenetv2-matched-frequency-format-val --output runs/imagenetv2 --batch-size 32 --threads 3
```

Nếu có ImageNet-1K validation chính thức sắp theo WordNet synset, có thể dùng `--dataset imagenet1k --data <validation-root>` thay cho ImageNetV2. Trong ô Colab, thêm `!` trước các lệnh shell.

### 4. Kiểm chứng cả hai thí nghiệm sau khi chạy lại

```bash
python scripts/check_results.py --imagenet runs/imagenetv2 --pet runs/pet-comparison-seed42
```

Lệnh trên yêu cầu cả hai thư mục chứa `predictions.csv` và các tệp kết quả tương ứng. Kết quả ImageNetV2 đã công bố trong repo gồm metrics, ví dụ, cấu hình và log, nhưng chưa có toàn bộ `predictions.csv`; do đó không thể tính lại độc lập từ từng dự đoán của lượt chạy gốc. Có thể dùng bước 1 để kiểm chứng riêng Pet hoặc chạy lại ImageNetV2 vào thư mục mới nếu cần.

## Tài liệu và khả năng tái lập

- [Phân tích paper](docs/paper-notes.md).
- [Experimental Setup và baseline](docs/baseline.md).
- [Random Erasing: thiết kế và cách chạy](docs/random-erasing.md).
- [Results and Discussion](reports/random-erasing.md).
- [Danh mục kết quả](results/README.md).
- [Báo cáo và checklist nộp bài](reports/README.md).

## Checkpoint đã fine-tune

[Download fine-tuned model checkpoints (Google Drive)](https://drive.google.com/drive/folders/1rKfIGe59WNMX_9EmM_8iMgBHr-yXoISv?usp=sharing)

Thư mục Google Drive dùng để bàn giao trọng số mô hình đã fine-tune. Khi tải checkpoint, đối chiếu với cấu hình của đúng lượt chạy và kiểm tra SHA-256 nếu có mã hash tham chiếu. Checkpoint của baseline chạy riêng không được dùng thay cho baseline của lượt so sánh Random Erasing `seed42`.

- [Cấu hình baseline chạy riêng](results/pet-baseline/config.json) · [SHA-256 checkpoint](results/pet-baseline/checkpoint.sha256).
- [Cấu hình lượt so sánh Random Erasing seed42](results/random-erasing/seed42/config.json).

Checkpoint có thể hỗ trợ suy luận và đánh giá lại mô hình tương ứng mà không cần huấn luyện lại. Để kiểm chứng các chỉ số đã lưu của Random Erasing, chỉ cần thực hiện bước 1 ở trên; không cần tải checkpoint hoặc dataset.

Các checkpoint và dataset lớn không cần đưa trực tiếp vào Git. Không ghi đè kết quả đã công bố bằng lượt chạy mới; ghi lại cấu hình và môi trường riêng vì kết quả có thể khác giữa các phiên bản thư viện hoặc thiết bị.
