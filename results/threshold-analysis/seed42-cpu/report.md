# Phân tích độ nhạy theo ngưỡng latency 15% (post-hoc)

Ngưỡng gốc 20% và mức giảm validation tối đa 2 pp được giữ nguyên trong các artifact. Ngưỡng 15% được khảo sát sau khi đã biết kết quả, không phải tiêu chí đặt trước và chưa được kiểm chứng độc lập.

| Giai đoạn | Size | Val giảm (pp) | Latency giảm (%) | Đạt ngưỡng gốc 20% | Đạt ngưỡng bổ sung 15% |
|---|---:|---:|---:|---|---|
| resize | 192 | 3.12 | 14.87 | Không | Không |
| resize | 160 | 7.20 | 27.17 | Không | Không |
| resize | 128 | 18.61 | 37.81 | Không | Không |
| finetune | 192 | 1.49 | 16.50 | Không | Có |
| finetune | 160 | 3.53 | 26.17 | Không | Không |

**Lựa chọn theo tiêu chí gốc:** 224 px ở cả hai giai đoạn.
**Ứng viên theo phân tích bổ sung:** 224 px ở resize-only, FT192 ở fine-tuning. FT192 và FT224 có cùng Test Accuracy quan sát được 85,64% (3.142/3.669).

Tính lại từ CSV bằng `python scripts/analyze_resolution_thresholds.py`. Script kiểm tra 20 hàng metrics từ prediction/timing, không huấn luyện hoặc chạy inference mới. Hash nguồn và kết quả chi tiết: [analysis.json](analysis.json). Không sửa các config hoặc kết quả gốc. CPU, một seed; chưa có kiểm chứng độc lập hoặc benchmark điện thoại.
