# M3 — Nguyễn Tuấn Khanh: thích nghi độ phân giải thấp

Giai đoạn 1 đã đo 224/192/160/128 trên cùng checkpoint; không có cấu hình thấp hơn đạt cả hai ngưỡng. Giai đoạn 2 tiếp tục fine-tune toàn bộ trọng số từ checkpoint đó ở 224/192/160. Nhánh 224 kiểm soát ảnh hưởng của huấn luyện bổ sung. Không dùng Random Erasing. Cả ba dùng cùng split, seed 42, 5 epoch, batch 32, AdamW lr 1e-4, weight decay .01. Augmentation chung: crop ngẫu nhiên bicubic, flip, color jitter; eval giữ crop fraction .875. Chọn checkpoint theo validation accuracy (tie giữ epoch sớm). Chọn độ phân giải theo validation accuracy giảm <=2 pp so với 224 fine-tune và latency giảm >=20%; fallback 224. Không dùng test để lựa chọn. Tất cả 6 tổ hợp resize/fine-tune được đo lại trên cùng CPU, FP32, batch 1, 3 rounds x100 forward sau 20 warmup mỗi round, thứ tự ngẫu nhiên; không tính preprocessing. MACs chỉ Conv2d và Linear. Một seed, một máy; không suy rộng sang thiết bị di động. Giữ nguyên tiêu chí gốc và artifact đã lưu. Phân tích bổ sung sau thực nghiệm (post-hoc): giữ mức giảm Validation Accuracy tối đa 2 pp, khảo sát ngưỡng giảm latency ít nhất 15%. FT192 đạt cả hai (1,49 pp; 16,50%); FT160 không đạt validation (3,53 pp). FT192 là ứng viên đề xuất nếu ưu tiên tốc độ theo ngưỡng bổ sung; FT224 vẫn là lựa chọn theo tiêu chí 20% đặt trước. Giai đoạn resize-only không có cấu hình nhỏ hơn đạt cả hai ngay cả ở ngưỡng 15%. Đây là phân tích trên kết quả đã biết, chưa được xác nhận độc lập; không thay đổi config, checkpoint, CSV hoặc kết quả chọn trước.

Chạy `python scripts/analyze_resolution_thresholds.py` để tái tính phân tích bổ sung từ CSV; không huấn luyện lại.

## Chạy CMD từ repo root

Giữ nguyên scripts/eval_resolution.py của giai đoạn 1. Giữ results/resolution/seed42-cpu/config.json (hash checkpoint và split được đối chiếu tự động). Dataset data/pet, split results/random-erasing/seed42/split.csv. Không cần tải lại checkpoint nếu file cũ còn nguyên.

```cmd
python -m unittest discover -s tests -p test_low_resolution.py -v
python scripts/train_low_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/lowres-smoke --threads 8 --smoke
python scripts/train_low_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output results/low-resolution/seed42-cpu --threads 8
```

Smoke chỉ 2 ảnh/lớp/split, 1 epoch, không dùng làm kết quả báo cáo. Full 3 nhánh x5 epoch. Output phải chưa tồn tại. Không commit checkpoint .pt; lưu Drive nếu cần. Nếu kết quả giai đoạn 1 đặt ở nơi khác, truyền --reference đường dẫn config.json. Kết quả training.csv, metrics.csv, predictions.csv, timings.csv, config.json, report.md và biểu đồ (nếu matplotlib có sẵn).
