# Kết quả thực nghiệm

| Thư mục | Nội dung | Phạm vi kiểm chứng |
|---|---|---|
| [imagenetv2/](imagenetv2/) | ImageNetV2 MatchedFrequency, 10.000 ảnh; config, metrics, examples và log | Top-1 60,96% được báo cáo; chưa có `predictions.csv` gốc trong repo để tính lại độc lập. |
| [pet-baseline/](pet-baseline/) | Baseline Pet chạy riêng; config, split, training, metrics, log, SHA-256 checkpoint | Có kết quả kiểm chứng đã lưu; dự đoán đầy đủ của lượt riêng không có trong repo. |
| [random-erasing/seed42/](random-erasing/seed42/) | Lượt so sánh cặp; config, metrics, training, predictions, split, verification | Có đủ bằng chứng để tính lại Top-1 và Macro-F1, đối chiếu manifest test và so sánh theo từng ảnh. |

Dùng lượt so sánh cặp cho bảng kết quả Random Erasing, không trộn với baseline chạy riêng. Xem [Experimental Setup](../docs/baseline.md) và [Results and Discussion](../reports/random-erasing.md).

## Kiểm tra kết quả Pet đã lưu

```bash
python -c "import json; from pathlib import Path; from scripts.check_results import check_pet; print(json.dumps(check_pet(Path('results/random-erasing/seed42')), indent=2))"
```

Để kiểm chứng toàn bộ thí nghiệm, cần `predictions.csv` của cả ImageNet và Pet trong các thư mục truyền cho `scripts/check_results.py`. Nếu chạy lại, dùng thư mục đầu ra mới, giữ kết quả gốc và ghi lại môi trường. Checkpoint và bản ghi lớn có thể giữ trong `runs/` hoặc chia sẻ bằng liên kết ngoài.
