# Báo cáo M3 — Fine-tuning ở độ phân giải thấp

Trạng thái: chưa chạy thực nghiệm giai đoạn 2. Không có số liệu giả.

Kết quả giai đoạn 1 (Test): 224: 80.21%, 7.845 ms; 192: 78.06%, 6.678 ms; 160: 74.03%, 5.714 ms; 128: 63.29%, 4.879 ms. Không có cấu hình thấp hơn đạt tiêu chí validation đã đặt.

Sau full run, dùng report.md và metrics.csv mới để so sánh resize với fine-tune cùng kích thước, và fine-tune 192/160 với fine-tune 224. Báo cáo cả accuracy, macro-F1, MACs, parameters, latency trung bình/P95, throughput. Nêu độ phân giải được chọn trước test, mức giảm latency và accuracy; nếu không đạt tiêu chí, ghi rõ. Không khẳng định cải tiến trên điện thoại.
