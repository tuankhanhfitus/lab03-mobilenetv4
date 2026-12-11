# Paper notes · Dương Châu Phát (24127480)

Phần phân tích paper và kiến trúc đã được bàn giao:

- [Phần phân tích paper và kiến trúc của Dương Châu Phát](../reports/ieee/phat-theory-preview.pdf).

## Nội dung đã chuẩn bị

- Thông tin trích dẫn MobileNetV4, ECCV 2024, DOI và nguồn tra cứu hạng CORE.
- Introduction, Related Work, sơ đồ MobileNetV4-Conv-Small, giải thích UIB, Mobile MQA, NAS và distillation.
- Đối chiếu luồng tensor với mã tham chiếu timm được liên kết tới commit cụ thể.
- Các kết quả tham chiếu của paper và cấu hình đánh giá bàn giao cho Lê Văn Quốc Khánh (24127418).
- Thuật ngữ vấn đáp, danh sách kiểm tra khi ghép báo cáo IEEE và tài liệu tham khảo.

## Mốc đối chiếu và bàn giao baseline

- Paper: *MobileNetV4: Universal Models for the Mobile Ecosystem*, ECCV 2024, DOI: https://doi.org/10.1007/978-3-031-73661-2_5.
- Mốc tác giả: Bảng 6, MNv4-Conv-S, ImageNet-1K Top-1 **73,8%** ở 224 × 224. Kiến trúc tại phụ lục Bảng 11. Không gộp với dòng **75,5%** có distillation bổ sung ở Bảng 9.
- Checkpoint đề xuất: `mobilenetv4_conv_small.e2400_r224_in1k` trong timm. Dùng `resolve_model_data_config` và `create_transform(..., is_training=False)` để xác nhận preprocessing thực tế; giữ input 224 khi đối chiếu mốc nêu trên.
- Chấm ImageNet bằng đầu ra 1.000 lớp, `model.eval()` và `torch.inference_mode()`. Ghi phiên bản thư viện, revision trọng số, preprocessing, manifest, số mẫu, số đúng và thiết bị.
- Checkpoint timm là đánh giá tương đương; không khẳng định tái lập chính xác trọng số/công thức huấn luyện của tác giả.
- Oxford-IIIT Pet có 37 lớp, là đánh giá chuyển giao khác giao thức ImageNet; không so trực tiếp accuracy Pet với 73,8% của paper.

## Đối chiếu với thực nghiệm của nhóm

Tài liệu này trình bày cơ sở lý thuyết, không thay thế log thực nghiệm. Kết quả đánh giá ImageNetV2 là 60,96% Top-1; kết quả Pet được báo cáo riêng theo 37 lớp. Xem [Experimental Setup](baseline.md) và [Results and Discussion](../reports/random-erasing.md) để đối chiếu các giá trị, checkpoint, giao thức và giới hạn của từng lượt chạy.

## Tài liệu IEEE

Nguồn và bản xem trước của phần lý thuyết nằm trong [reports/ieee](../reports/ieee/README.md). Ba mục Introduction, Related Work và Proposed Model/Method trình bày sơ đồ vector UIB và Conv-Small, hàm mất mát, trích dẫn và phạm vi thực nghiệm.

[Báo cáo nhóm](../reports/ieee/Lab03_MobileNetV4_IEEE.pdf) · [Video demo](../video/Lab03_MobileNetV4_Demo.mp4).

Các bản preview và [gợi ý thuyết minh](../reports/ieee/PhatDuong_video-guide.txt) là tài liệu hỗ trợ; dùng báo cáo nhóm và kết quả lượt chạy cặp làm nguồn chính khi trình bày.
