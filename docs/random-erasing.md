# Lab 03 · Phần Nguyễn Tuấn Khanh (24127415)

Thử nghiệm Random Erasing trên MobileNetV4-Conv-Small fine-tune cho Oxford-IIIT Pet. Hai lượt chạy khởi tạo từ cùng trọng số, dùng cùng tập train/validation và chọn checkpoint theo accuracy trên validation. Tập test được đánh giá ở hai điều kiện, ảnh gốc và ảnh che khoảng 25% diện tích. Mỗi ảnh có vị trí che cố định theo seed và chỉ số ảnh. Giá trị điền bằng 0 trên tensor đã chuẩn hóa.

## Chạy thử rồi chạy thí nghiệm

Dùng Python 3.10 trở lên. Google Colab có GPU phù hợp để chạy cả hai lượt. Chạy các lệnh tại thư mục đã giải nén. Lần đầu cần Internet để tải dữ liệu và trọng số.

```bash
python -m pip install -r requirements.txt
python scripts/run_random_erasing.py --output runs/smoke --epochs 1
python scripts/run_random_erasing.py --output runs/seed42 --epochs 5 --seed 42
```

Trên Colab thêm `!` trước mỗi lệnh khi chạy trong ô notebook. Mỗi lượt cần đường dẫn output mới. Nếu đủ thời gian, chạy thêm với seed khác và báo cáo trung bình cùng độ dao động. Nếu đã có pipeline của Lê Văn Quốc Khánh (24127418), ghép Random Erasing ngay sau phép biến đổi tensor dành cho train, dùng lại split, checkpoint khởi tạo và cấu hình của nhóm, rồi chạy lại cả hai cấu hình.

## Đầu ra

- `config.json` ghi cấu hình và các chỉ số ảnh thuộc train/validation.
- `metrics.csv` chứa bốn hàng, tương ứng với hai mô hình trên hai điều kiện test.
- `predictions.csv` chứa nhãn thật và nhãn dự đoán theo thứ tự mẫu test. Nối theo `condition` và `test_index` để tìm ảnh hai mô hình dự đoán khác nhau.
- Hai tệp checkpoint chứa trọng số tốt nhất theo validation accuracy.

## Viết Results and Discussion

Điền số liệu từ metrics.csv vào bảng kết quả, nhân accuracy và macro-F1 với 100 nếu trình bày theo phần trăm. Với mỗi điều kiện, lấy chênh lệch accuracy giữa hai bản và báo theo điểm phần trăm. Chọn ví dụ cả hai cùng sai, chỉ baseline sai, và chỉ Random Erasing sai nếu có. Ghi nhãn thật, dự đoán và vùng che. Khi quay video, mở code tại dòng tạo RandomErasing, hiển thị lệnh và log, sau đó giải thích bảng và một ví dụ ảnh.

Giả thuyết được ủng hộ nếu bản Random Erasing xử lý ảnh bị che tốt hơn; đánh giá đồng thời mức thay đổi trên ảnh gốc. Một mức che tổng hợp và một seed chỉ cho bằng chứng trong điều kiện đã đo. Khi đưa số liệu vào báo cáo, ghi kèm checkpoint, seed và commit thực tế.

Nguồn paper: https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php
