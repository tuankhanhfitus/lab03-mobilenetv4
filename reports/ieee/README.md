# Báo cáo IEEE

[Báo cáo PDF nhóm](Lab03_MobileNetV4_IEEE.pdf) là đường dẫn báo cáo chính thức trong repository. Khi cập nhật bản cuối, đồng bộ PDF và nguồn LaTeX tương ứng; kiểm tra đúng template IEEE Conference của Moodle.

## Phần lý thuyết · Dương Châu Phát (24127480)

- `sections/phat-theory.tex`: nguồn phần Introduction, Related Work và Proposed Model/Method; sử dụng `amsmath`, `amssymb`, `graphicx`, `url`.
- Sơ đồ vector được vẽ trực tiếp bằng LaTeX.

## Experimental Setup · Lê Văn Quốc Khánh (24127418)

- [Nguồn Experimental Setup](sections/khanh-experimental-setup.tex).

## Results and Discussion · Nguyễn Tuấn Khanh (24127415)

- [Kết quả và phân tích lỗi](../random-erasing.md).
- [Bằng chứng của lượt chạy cặp](../../results/random-erasing/seed42/).

Các bản preview chỉ chứa từng phần, không thay thế báo cáo nhóm. Cả bốn hàng trong bảng so sánh lấy từ cùng lượt `seed42`. Không trộn baseline chạy riêng với baseline của lượt chạy cặp. Khi kiểm tra báo cáo cuối, đối chiếu số liệu với metrics và verification, ghi rõ giới hạn kiểm chứng ImageNetV2, đồng thời kiểm tra citations và bố cục PDF.

[Checklist báo cáo và video](../README.md)
