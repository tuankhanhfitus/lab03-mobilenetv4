# Nguyễn Tuấn Khanh — Results and Discussion

Hai thí nghiệm đã hoàn tất. Giai đoạn 1 giữ checkpoint cố định, đánh giá 224/192/160/128; giai đoạn 2 fine-tune độc lập 224/192/160 từ cùng checkpoint với 5 epoch mỗi nhánh. Không dùng Random Erasing ở giai đoạn 2. Test không dùng chọn checkpoint hoặc resolution.

- [Giai đoạn 1: bảng đầy đủ](../results/resolution/seed42-cpu/report.md)
- [Giai đoạn 2: bảng đầy đủ](../results/low-resolution/seed42-cpu/report.md)
- [Kiểm chứng giai đoạn 1](../results/resolution/seed42-cpu/verification.json), [giai đoạn 2](../results/low-resolution/seed42-cpu/verification.json)

| FT size | Test correct | Test Accuracy (%) | Val Accuracy (%) | Latency (ms) | MACs (M) | Images/s |
|---:|---:|---:|---:|---:|---:|---:|
|224|3142|85.64|89.54|8.288|184.773|120.65|
|192|3142|85.64|88.04|6.921|136.090|144.49|
|160|3040|82.86|86.01|6.119|94.897|163.41|

FT192 vs FT224: latency giảm 16.50%, MACs giảm 26.35%, throughput tăng 19.76%, test accuracy cùng số ảnh đúng, Macro-F1 85.44% vs 85.43%. Validation giảm 1.49 pp; FT192 đáp ứng tiêu chí đánh giá hiện tại. FT160 giảm latency 26.17%, nhưng validation giảm 3.53 pp. Số tham số 2,540,421 không đổi.

Cả 20 hàng metric được tính lại từ predictions/timings; các checkpoint FT trong ZIP người dùng cung cấp khớp hash. Không đo lại forward, MACs và parameter counts không được profile độc lập. Tất cả phép so sánh latency lấy từ cùng lượt đo tương ứng. Một seed và CPU, timing chỉ forward, không suy rộng tới điện thoại. Tiêu chí đánh giá hiện tại: Validation Accuracy giảm tối đa 2 pp và latency giảm ít nhất 15% so với đối chứng 224. FT192 đạt cả hai (1,49 pp; 16,50%), được đề xuất khi ưu tiên tốc độ; FT160 không đạt validation (3,53 pp). Không cấu hình resize-only nhỏ hơn 224 nào đạt cả hai. Ngưỡng 15% được khảo sát sau thực nghiệm; kết quả cần xác nhận độc lập. Các artifact và lựa chọn gốc không đổi; xem hồ sơ phân tích. Cải thiện 192 là trade-off quan sát, không phải chứng minh tương đương thống kê.
