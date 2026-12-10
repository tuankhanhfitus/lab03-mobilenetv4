# Random Erasing · Khanh Nguyen

## Giả thuyết

Random Erasing khi fine-tune có thể cải thiện độ chính xác khi ảnh test bị che một phần.

## Kết quả

Điền số liệu từ `metrics.csv` sau khi chạy.

| Mô hình | Ảnh test | Top-1 accuracy | Macro-F1 |
|---|---|---|---|
| Baseline | Gốc | | |
| Random Erasing | Gốc | | |
| Baseline | Bị che | | |
| Random Erasing | Bị che | | |

## Phân tích

Ghi mức thay đổi trên cả hai điều kiện, ví dụ dự đoán sai đại diện, seed và mức che. Liên kết bảng số liệu và cấu hình đã dùng.
