# Đánh giá hiện tại theo ngưỡng latency 15%

Tiêu chí hiện tại: giảm latency ít nhất 15% và giảm validation accuracy tối đa 2 pp. Ngưỡng này được khảo sát sau khi có kết quả, chưa được kiểm chứng độc lập. Quy tắc lịch sử và kết quả gốc được lưu trong config và analysis.json.

| Giai đoạn | Size | Val giảm (pp) | Latency giảm (%) | Đạt cả hai tiêu chí |
|---|---:|---:|---:|---|
| resize | 192 | 3.12 | 14.87 | Không |
| resize | 160 | 7.20 | 27.17 | Không |
| resize | 128 | 18.61 | 37.81 | Không |
| finetune | 192 | 1.49 | 16.50 | Có |
| finetune | 160 | 3.53 | 26.17 | Không |

**Đề xuất theo tiêu chí hiện tại:** 224 px ở resize-only, FT192 ở fine-tuning. FT192 và FT224 có cùng Test Accuracy quan sát được 85,64% (3.142/3.669).

Tính lại từ CSV bằng `python scripts/analyze_resolution_thresholds.py`. Script kiểm tra 20 hàng metrics từ prediction/timing, không huấn luyện hoặc chạy inference mới. Hash nguồn và kết quả chi tiết: [analysis.json](analysis.json). Không sửa các config hoặc kết quả gốc. CPU, một seed; chưa có kiểm chứng độc lập hoặc benchmark điện thoại.
