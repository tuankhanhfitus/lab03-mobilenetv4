# Kết quả thực nghiệm

- [ImageNetV2 MatchedFrequency](imagenetv2/) lưu cấu hình, kết quả trên 10.000 ảnh, các ví dụ dự đoán và log đánh giá.
- [Baseline Oxford-IIIT Pet, seed 42](pet-baseline/) lưu cấu hình, manifest chia tập, log huấn luyện, kết quả test và SHA-256 của checkpoint.
- [Experimental Setup của Lê Văn Quốc Khánh (24127418)](../docs/baseline.md) mô tả giao thức và cách chạy lại.

Tạo thư mục theo thí nghiệm và seed, ví dụ `results/random-erasing/seed42/`. Sau khi chạy, lưu `metrics.csv`, bảng hoặc hình chọn lọc và thông tin cần thiết để chạy lại. Để checkpoint và các bản ghi lớn trong `runs/` hoặc chia sẻ bằng liên kết ngoài.
