# Cập nhật repo hiện tại

Giải nén ZIP vào thư mục `C:\Users\admin\Downloads\lab03_mobilenetV4`, chọn ghi đè các file cùng tên của patch. Đây là patch tích hợp, không phải repo hoàn chỉnh. Giữ nguyên các script cũ, split, dataset, checkpoint và kết quả Random Erasing/ImageNetV2. Sao lưu README và báo cáo cũ nếu muốn lưu phiên bản riêng. Kiểm tra git status trước và sau.

Chạy CMD từ repo root:

```cmd
python scripts/verify_resolution_results.py results/resolution/seed42-cpu
python scripts/verify_resolution_results.py results/low-resolution/seed42-cpu
python -m unittest discover -s tests -p test_eval_resolution.py -v
python -m unittest discover -s tests -p test_low_resolution.py -v
git status --short
```

Hai verification phải PASS. Kiểm tra `git status` rồi stage các đường dẫn cụ thể:

```cmd
git add README.md APPLY_PATCH.md scripts/eval_resolution.py scripts/train_low_resolution.py scripts/verify_resolution_results.py docs/resolution.md docs/low_resolution.md docs/demo_resolution.md reports/resolution.md reports/low_resolution.md reports/README.md reports/ieee results/README.md tests/test_eval_resolution.py tests/test_low_resolution.py
git add results/resolution/seed42-cpu/*.csv results/resolution/seed42-cpu/*.json results/resolution/seed42-cpu/*.md results/resolution/seed42-cpu/*.png
git add results/low-resolution/seed42-cpu/*.csv results/low-resolution/seed42-cpu/*.json results/low-resolution/seed42-cpu/*.md results/low-resolution/seed42-cpu/*.png
git diff --cached --stat
git diff --cached --name-only
```

Nếu có `.pt`, dataset, `.venv` trong staging, bỏ staging các file đó trước khi commit. Không xóa checkpoint trên máy. Sau khi kiểm tra, dùng `git commit -m "Evaluate resolution adaptation and update MobileNetV4 report"` và `git push origin main`.

Upload ba checkpoint FT từ ZIP seed42-cpu(1).zip lên Drive, kiểm tra hash với config.json và quyền truy cập, cập nhật link thật trong README. Quay video mới theo kịch bản; kiểm tra báo cáo PDF và zip nộp đúng yêu cầu thầy. Không dùng video cũ như bằng chứng cho thực nghiệm mới. Chưa có quyền xác nhận thay đổi trên repo local hoặc remote của bạn.
