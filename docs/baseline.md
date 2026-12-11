# Experimental Setup · Lê Văn Quốc Khánh (24127418)

## Đánh giá đối chiếu với paper

MobileNetV4-Conv-Small đạt **73,8% Top-1** trên ImageNet-1K validation theo Bảng 6 của [paper MobileNetV4](https://arxiv.org/html/2404.10518v2#S7.SS1). Lượt đánh giá của nhóm dùng checkpoint công khai [timm/mobilenetv4_conv_small.e2400_r224_in1k](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/tree/331fb803779522b685cf942e15f914fb6741c1eb) và tập **ImageNetV2 MatchedFrequency** gồm 10.000 ảnh mới của cùng 1.000 lớp. Tập này có phân phối ảnh và giao thức khác ImageNet-1K validation, nên hai trị số chỉ dùng để đối chiếu trong ngữ cảnh từng bộ dữ liệu.

Kết quả đo trên toàn bộ ImageNetV2 MatchedFrequency là **60,96% Top-1 (6.096/10.000)**. Một ví dụ đúng có nhãn và dự đoán cùng là *tench*. Một ví dụ sai có nhãn *brambling* nhưng mô hình dự đoán *house finch*. Danh sách ảnh, nhãn, dự đoán, chỉ số và cấu hình nằm trong [kết quả ImageNetV2](../results/imagenetv2/).

Mô hình nhận ảnh RGB, resize cạnh ngắn về 256 bằng bicubic, cắt giữa 224 × 224, chuẩn hóa theo mean `(0.485, 0.456, 0.406)` và std `(0.229, 0.224, 0.225)`. Mã dùng `model.eval()` với `torch.inference_mode()`, nhận 1.000 logits mỗi ảnh và lấy `argmax`. Mã đọc số nguyên từ tên thư mục ImageNetV2 làm chỉ số lớp, đối chiếu với danh sách synset của timm và kiểm tra đúng 10 ảnh mỗi lớp. Với ImageNet-1K, tên thư mục là synset thay vì chỉ số nguyên. Top-1 bằng số ảnh phân loại đúng chia tổng ảnh đã chấm.

## Baseline Oxford-IIIT Pet

| Thành phần | Cấu hình |
|---|---|
| Dữ liệu | 37 giống thú cưng. Chia `trainval` chính thức theo lớp thành 2.944 ảnh train và 736 ảnh validation. Giữ 3.669 ảnh test chính thức. |
| Seed | Train, chia dữ liệu và vị trí che đều dùng seed 42. `split.csv` lưu tên ảnh và chỉ số lớp từng tập. |
| Mô hình | Giữ backbone từ checkpoint timm cùng revision, thay đầu 1.000 lớp bằng đầu tuyến tính 37 lớp rồi fine-tune toàn bộ mô hình. |
| Tiền xử lý | Train dùng crop ngẫu nhiên, lật ngang và ColorJitter mặc định của timm. Seed được đặt cho cả Python và PyTorch. Validation/test resize và center crop 224 × 224, chuẩn hóa giống lượt ImageNetV2. |
| Huấn luyện | 5 epoch, batch 32, cross-entropy, AdamW với learning rate 0,0003 và weight decay 0,01. Chọn Top-1 cao nhất trên validation ảnh gốc, ưu tiên epoch sớm hơn khi hòa. |
| Đánh giá | Top-1 và macro-F1 trên 37 lớp. Chấm ảnh gốc và ảnh che hình vuông 112 × 112. Vị trí che xác định bởi `mask_seed + test_index`, giá trị vùng che bằng 0 sau chuẩn hóa. |

Tập validation chỉ dùng chọn checkpoint. Mô hình chấm test sau khi checkpoint đã được chọn. Mã đối chiếu tên ảnh giữa ba tập và lưu dự đoán từng mẫu để tính lại Top-1 và macro-F1. Macro-F1 là trung bình F1 của 37 lớp với cùng trọng số cho mọi lớp. Nguồn dữ liệu và hướng dẫn tải ở [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/).

Theo [log huấn luyện](../results/pet-baseline/training.csv), checkpoint được chọn ở **epoch 4**, đạt Top-1 validation **81,79% (602/736)**.

| Tập test chính thức | Số đúng / số ảnh | Top-1 | Macro-F1 |
|---|---:|---:|---:|
| Ảnh gốc | 2.873 / 3.669 | 78,30% | 77,77% |
| Ảnh che 25% | 2.204 / 3.669 | 60,07% | 59,67% |

Top-1 của baseline trong lượt chạy riêng giảm **18,23 điểm phần trăm** khi che ảnh. Bảng so sánh của nhóm dùng baseline được huấn luyện trong cùng lượt `pet-comparison-seed42` với bản Random Erasing. Baseline của lượt chạy cặp đạt **80,21%** trên ảnh gốc và **59,77%** trên ảnh che. [Kết quả lượt baseline riêng](../results/pet-baseline/) · [Bảng so sánh của lượt chạy cặp](../reports/random-erasing.md)

## Chạy lại và bàn giao

- Các lượt chính thức dùng Windows, CPU AMD Ryzen 7 PRO 4750U, Python 3.13.3, PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, timm 1.0.32 và scikit-learn 1.7.2. Lượt ImageNetV2 dùng 3 luồng CPU. Lượt Pet dùng 8 luồng CPU.
- Các lệnh cài đặt, tải dữ liệu và chạy mới nằm trong [README](../README.md). Có thể truyền `--weights` trỏ tới `model.safetensors` đã tải để chạy ngoại tuyến. Hai script xác minh SHA-256 của checkpoint trước khi nạp.
- Thư mục cục bộ `runs/pet-baseline-seed42/` lưu `baseline.pt` và dự đoán mỗi ảnh. Repo lưu [cấu hình, split, bảng chỉ số và log](../results/pet-baseline/) cùng [SHA-256 của baseline.pt](../results/pet-baseline/checkpoint.sha256) để xác minh tệp bàn giao. `training.csv` ghi loss, Top-1 và những epoch cập nhật checkpoint tốt nhất.
- Dùng `--from-run` để chấm lại checkpoint đã lưu. Chọn một thư mục đầu ra mới cho lượt chấm lại.

```bash
python scripts/run_random_erasing.py --data data/pet --from-run runs/pet-baseline-seed42 --variant baseline --threads 8 --output runs/pet-baseline-reeval
python scripts/check_results.py --imagenet runs/imagenetv2 --pet runs/pet-baseline-reeval
```

- Khi ghép thí nghiệm Random Erasing, dùng cùng tập ảnh, split seed, mask seed và cấu hình baseline ở trên. Script dùng cùng trọng số khởi tạo trong mỗi cặp và giữ luồng ngẫu nhiên của crop/lật độc lập với phép Random Erasing.

Lượt chấm lại từ `baseline.pt` cho cùng split, bảng chỉ số và toàn bộ **7.338 dự đoán** trên hai điều kiện test. Lệnh kiểm tra cũng tính lại Top-1 và macro-F1 từ dự đoán từng ảnh. [Kết quả kiểm tra](../results/pet-baseline/verification.json)
