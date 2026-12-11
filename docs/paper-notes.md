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

## Phần còn phải đối chiếu khi tích hợp

Tài liệu này là phân tích và đề xuất giao thức, **không phải log kết quả thực nghiệm của nhóm**. Lê Văn Quốc Khánh (24127418) cần xác nhận model/checkpoint, preprocessing, split và cấu hình chạy thực tế. Abstract và kết luận thực nghiệm chỉ hoàn thiện sau khi có số liệu baseline/Random Erasing. PDF hiện tại là phần bàn giao cá nhân, chưa phải báo cáo nhóm theo mẫu IEEE.

## Phần lý thuyết đã chuyển sang IEEE

Nguồn LaTeX dùng lớp IEEEtran và bản PDF xem trước nằm trong [reports/ieee](../reports/ieee/README.md). Ba mục Introduction, Related Work, Proposed Model/Method có sơ đồ vector UIB và Conv-Small, phương trình loss, trích dẫn và mô tả phạm vi thực nghiệm hiện tại. Xem file README để ghép vào nguồn IEEE chung; repo chưa có toàn bộ bài IEEE chung.

Lời gợi ý thuyết minh tiếng Việt, nội dung cần hiểu và câu hỏi tự ôn nằm trong [PhatDuong_video-guide.txt](../reports/ieee/PhatDuong_video-guide.txt). Video chưa được quay. Phần thực nghiệm và kết quả phải ghép theo cấu hình paired run hiện tại, không trộn với lượt baseline cũ.
