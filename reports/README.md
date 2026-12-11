# Báo cáo và video

| Nội dung | Phụ trách |
|---|---|
| Introduction, Related Work, kiến trúc | Dương Châu Phát (24127480) |
| Experimental Setup | Lê Văn Quốc Khánh (24127418) |
| Results and Discussion, Conclusion | Nguyễn Tuấn Khanh (24127415) |
| Abstract, trích dẫn và kiểm tra lần cuối | Cả nhóm |

## Báo cáo và bằng chứng

- [Báo cáo PDF nhóm](ieee/Lab03_MobileNetV4_IEEE.pdf).
- [Kết quả và phân tích Random Erasing](random-erasing.md).
- [Video demo](../video/Lab03_MobileNetV4_Demo.mp4).

## Checklist

- [x] Có kết quả đánh giá tương đương, đánh giá trên dataset mới và bảng so sánh baseline với Random Erasing.
- [x] Có phân tích lỗi và bằng chứng kiểm chứng cho lượt so sánh Pet.
- [x] Đã kiểm chứng dự đoán ImageNetV2 và lượt so sánh Pet bằng `check_results.py`.
- [x] Đã bàn giao ba checkpoint fine-tune và đối chiếu SHA-256.
- [ ] Đối chiếu PDF trên GitHub với bản đã nộp Moodle; giữ nguyên báo cáo đã nộp.
- [ ] Xem lại video, xác nhận không quá 30 phút và có trình bày đóng góp, triển khai, so sánh và phân tích.
- [x] Báo cáo PDF đã được nộp trước khi hoàn tất kiểm chứng bổ sung.
- [ ] Xác nhận bài nộp ZIP trên Moodle và quyền truy cập các đường dẫn.

Bằng chứng: [kiểm chứng tổng hợp](../results/verification.json), [dự đoán ImageNetV2](../results/imagenetv2/predictions.csv) và [checkpoint](https://drive.google.com/drive/folders/1rKfIGe59WNMX_9EmM_8iMgBHr-yXoISv). Kiểm chứng từ dự đoán đã lưu không thay thế việc chạy lại inference.

Báo cáo PDF được giữ nguyên theo phiên bản đã nộp. Các tài liệu Markdown phản ánh trạng thái kiểm chứng bổ sung mới nhất; số liệu nghiên cứu không thay đổi.
