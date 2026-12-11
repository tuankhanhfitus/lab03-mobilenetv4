# Kết quả Random Erasing · Nguyễn Tuấn Khanh (24127415)

## Thiết lập

So sánh hai lượt fine-tune MobileNetV4-Conv-Small trên Oxford-IIIT Pet với cùng trọng số khởi tạo và cách chia dữ liệu. Có 2.944 ảnh train, 736 ảnh validation và 3.669 ảnh test. Mỗi mô hình được huấn luyện 5 epoch, batch size 32, trên CPU. Seed huấn luyện, chia tập và tạo mặt nạ đều là 42. Random Erasing được áp dụng khi huấn luyện cấu hình cải tiến. Cả hai checkpoint được đánh giá trên cùng ảnh gốc và cùng ảnh che 25% diện tích.

Theo validation accuracy, baseline đạt tốt nhất ở epoch 5 (85,19%) và Random Erasing ở epoch 4 (84,24%).

## Results and Discussion

| Mô hình | Điều kiện test | Số đúng / tổng | Top-1 | Macro-F1 |
|---|---|---:|---:|---:|
| Baseline | Ảnh gốc | 2.943 / 3.669 | 80,21% | 79,97% |
| Random Erasing | Ảnh gốc | 2.899 / 3.669 | 79,01% | 78,61% |
| Baseline | Ảnh che 25% | 2.193 / 3.669 | 59,77% | 59,44% |
| Random Erasing | Ảnh che 25% | 2.363 / 3.669 | 64,40% | 64,16% |

Trên ảnh bị che, Random Erasing tăng Top-1 **4,63 điểm phần trăm** và Macro-F1 **4,72 điểm phần trăm**, với tổng số dự đoán đúng tăng 170. Trên ảnh gốc, Top-1 giảm **1,20 điểm phần trăm** và Macro-F1 giảm **1,36 điểm phần trăm**, với tổng số dự đoán đúng giảm 44. Mức sụt Top-1 khi chuyển từ ảnh gốc sang ảnh bị che là 20,44 điểm phần trăm ở baseline và 14,61 ở bản Random Erasing.

Kết quả ủng hộ giả thuyết rằng Random Erasing giúp mô hình chịu che khuất tốt hơn trong giao thức này. Độ chính xác trên ảnh gốc giảm nhẹ. Kết luận giới hạn ở một seed, một mức che tổng hợp và bộ dữ liệu Oxford-IIIT Pet.

## Phân tích lỗi theo từng ảnh

Cả hai mô hình đều dự đoán đúng ba ảnh dưới đây ở điều kiện ảnh gốc. Sau khi che 25% ảnh, dự đoán thay đổi như sau.

| Ảnh (chỉ số test) | Nhãn thật | Baseline khi che | Random Erasing khi che |
|---|---|---|---|
| `Abyssinian_223.jpg` (17) | Abyssinian | American Bulldog | Abyssinian |
| `Abyssinian_202.jpg` (1) | Abyssinian | Miniature Pinscher | Miniature Pinscher |
| `Abyssinian_201.jpg` (0) | Abyssinian | Abyssinian | Miniature Pinscher |

Ở ảnh thứ nhất, mô hình huấn luyện với Random Erasing giữ được nhãn đúng sau khi che, trong khi baseline dự đoán sai. Ở ảnh thứ hai, cả hai mô hình cùng đổi sang một nhãn sai. Ngược lại, ở ảnh thứ ba, baseline vẫn dự đoán đúng nhưng Random Erasing nhầm sang Miniature Pinscher. Ba ví dụ được chọn dựa trên dự đoán từng ảnh, minh họa cả lợi ích và giới hạn của phương pháp.

Trên toàn bộ 3.669 ảnh test bị che, có 559 ảnh chỉ Random Erasing dự đoán đúng và 389 ảnh chỉ baseline dự đoán đúng. Chênh lệch 170 ảnh tương ứng với mức tăng Top-1 là 4,63 điểm phần trăm. Như vậy, Random Erasing cải thiện khả năng chịu che khuất xét trên toàn tập test nhưng không đảm bảo cải thiện trên từng ảnh. Chưa thể xác định nguyên nhân cụ thể của mỗi lỗi nếu không phân tích thêm ảnh và vùng bị che.

## Bằng chứng thực nghiệm

- [Bảng chỉ số gốc](../results/random-erasing/seed42/metrics.csv)
- [Dự đoán từng ảnh](../results/random-erasing/seed42/predictions.csv)
- [Cấu hình](../results/random-erasing/seed42/config.json) và [log huấn luyện](../results/random-erasing/seed42/training.csv)
- [Danh sách phân chia dữ liệu](../results/random-erasing/seed42/split.csv)
- [Kết quả kiểm chứng](../results/random-erasing/seed42/verification.json) (từ hàm `check_pet()` trong `scripts/check_results.py`)
