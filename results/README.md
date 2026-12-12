# Kết quả thực nghiệm

| Thư mục | Nội dung | Phạm vi kiểm chứng |
|---|---|---|
| [imagenetv2/](imagenetv2/) | ImageNetV2 MatchedFrequency, 10.000 ảnh; config, metrics, examples, log và predictions | Đã tính lại Top-1 60,96% (6.096/10.000) từ dự đoán gốc. |
| [pet-baseline/](pet-baseline/) | Baseline Pet chạy riêng; config, split, training, metrics, log, SHA-256 checkpoint | Có kết quả kiểm chứng đã lưu; dự đoán đầy đủ của lượt riêng không có trong repo. Checkpoint gốc đã bàn giao và khớp SHA-256. |
| [random-erasing/seed42/](random-erasing/seed42/) | Lượt so sánh cặp; config, metrics (gồm bốn chỉ số hiệu năng), training, predictions, split, verification | Có đủ bằng chứng để tính lại Top-1 và Macro-F1, đối chiếu manifest test và so sánh theo từng ảnh. Quy trình và môi trường đo hiệu năng nằm trong `inference_benchmark`. |
| [resolution/baseline-224/](resolution/baseline-224/) | Baseline 224 px cho hướng tối ưu độ phân giải, dùng checkpoint cặp seed42 | Có CSV tổng hợp, thời gian từng forward, cấu hình CPU batch 1, log và đối chiếu lại dự đoán test. Xem [hướng dẫn bàn giao](../docs/resolution-benchmark.md). |

Dùng lượt so sánh cặp cho bảng kết quả Random Erasing, không trộn với baseline chạy riêng. Xem [Experimental Setup](../docs/baseline.md) và [Results and Discussion](../reports/random-erasing.md).

## Kiểm chứng ImageNetV2 và lượt so sánh Pet đã lưu

```bash
python scripts/check_results.py --imagenet results/imagenetv2 --pet results/random-erasing/seed42
```

Lệnh đã chạy thành công, xác nhận các chỉ số ImageNetV2 và Pet, số mẫu từng split và chênh lệch giữa hai mô hình. Xem [verification.json tổng hợp](verification.json). Kiểm chứng này sử dụng dự đoán đã lưu, không chạy lại inference hoặc training.

## Kiểm tra riêng kết quả Pet đã lưu

```bash
python -c "import json; from pathlib import Path; from scripts.check_results import check_pet; print(json.dumps(check_pet(Path('results/random-erasing/seed42')), indent=2))"
```

Nếu chạy lại, dùng thư mục đầu ra mới, giữ kết quả gốc và ghi lại môi trường. Ba checkpoint đã fine-tune được cung cấp trên [Google Drive](https://drive.google.com/drive/folders/1rKfIGe59WNMX_9EmM_8iMgBHr-yXoISv); xem [README gốc](../README.md) để đối chiếu SHA-256.
