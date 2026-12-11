# Bàn giao các mục báo cáo IEEE

## Phần lý thuyết · Dương Châu Phát (24127480)

- `phat-theory-preview.pdf`: bản xem trước ba mục lý thuyết theo IEEEtran conference A4, chưa phải toàn bộ báo cáo nhóm.
- `sections/phat-theory.tex`: ghép sau Abstract vào báo cáo chung. Cần các gói amsmath, amssymb, graphicx, url. Giữ citation keys và chuyển bibliography trong phat-theory-preview.tex sang tài liệu chung.
- Ghép Results and Discussion, Abstract và Conclusion theo số liệu thực nghiệm đã đối chiếu.
- Sơ đồ vector được vẽ trực tiếp bằng LaTeX, không dùng HTML. Lệnh biên dịch: tectonic reports/ieee/phat-theory-preview.tex.
- Chưa có mẫu Moodle trong repo. Bản này dùng IEEEtran tiêu chuẩn; cần đối chiếu các tùy chỉnh riêng nếu mẫu Moodle có yêu cầu khác.
- `PhatDuong_video-guide.txt`: lời gợi ý và câu hỏi ôn tập, không phải video đã quay.

## Experimental Setup · Lê Văn Quốc Khánh (24127418)

- [Mục Experimental Setup](sections/khanh-experimental-setup.tex) đặt sau Proposed Model/Method và trước Results and Discussion bằng `\input{sections/khanh-experimental-setup}`. Mục dùng các gói `amsmath` và `url`, cùng năm khóa trích dẫn đã có trong phần Dương Châu Phát (24127480) (`timm`, `imagenetv2`, `mnv4`, `pet`, `erasing`).
- [PDF xem trước](khanh-setup-preview.pdf) dùng IEEEtran conference A4. Chạy `tectonic reports/ieee/khanh-setup-preview.tex` để dựng lại.
- [Lời trình bày cho video](KhanhLe_video-guide.txt) có thời lượng khoảng 3 phút và chỉ rõ tệp mở khi quay.
- Cả bốn hàng trong [bảng Random Erasing](../random-erasing.md) lấy từ cùng lượt `pet-comparison-seed42`. [Bằng chứng của lượt chạy](../../results/random-erasing/seed42/)
