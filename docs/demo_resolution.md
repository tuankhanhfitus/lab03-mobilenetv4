# Kịch bản demo cập nhật (khoảng 7–9 phút)

Không cần huấn luyện lại khi quay. Chuẩn bị terminal tại repo, báo cáo IEEE mới, hai hình accuracy_latency.png và các bảng metrics.csv. Video cũ không thay thế demo mới. Các lệnh dưới đây chỉ xác minh artifact đã lưu, không phải inference trực tiếp.

| Thời lượng | Người trình bày | Màn hình và nội dung |
|---|---|---|
| 0:00–1:30 | Dương Châu Phát | Paper, mục tiêu Accuracy–Latency, UIB, Conv-Small; giải thích tại sao giảm H/W giúp giảm MACs. MQA thuộc Hybrid, không có trong Conv-Small. |
| 1:30–3:00 | Lê Văn Quốc Khánh | Checkpoint timm, 60,96% ImageNetV2 không phải tái lập ImageNet-1K; 37 lớp Pet, split 2944/736/3669; baseline 224 và hash. |
| 3:00–5:00 | Nguyễn Tuấn Khanh | Mở eval_resolution.py, bảng resize-only; 160 giảm latency nhưng mất accuracy; mở train_low_resolution.py, chỉ ra 3 nhánh cùng khởi tạo, 5 epoch, validation chọn checkpoint. |
| 5:00–6:30 | Nguyễn Tuấn Khanh | Chạy hai lệnh verify bên dưới; mở metrics và biểu đồ FT. 192 cùng 3142/3669 với 224, latency 8,288 xuống 6,921 ms; MACs 184,77 xuống 136,09 M. |
| 6:30–8:00 | Nguyễn Tuấn Khanh | Giải thích tiêu chí gốc 20% giữ 224; phân tích bổ sung 15% chọn ứng viên FT192 (val giảm 1,49 pp, latency giảm 16,50%); FT160 không đạt validation. Một CPU, một seed; Random Erasing là phụ. |

```cmd
python scripts/verify_resolution_results.py results/resolution/seed42-cpu
python scripts/verify_resolution_results.py results/low-resolution/seed42-cpu
python scripts/analyze_resolution_thresholds.py
```

Nếu cần chứng minh chạy pipeline trực tiếp, chuẩn bị dataset/checkpoint và chạy smoke với output mới (lệnh trong README). Smoke không đại diện kết quả chính thức.

## Lời kết đề xuất

Nhóm em giữ nguyên Conv-Small, thay đổi độ phân giải và fine-tune để học thích nghi. 192 pixel có cùng độ chính xác test quan sát được với đối chứng fine-tuning 224, giảm latency 16,50% và MACs 26,35%. Theo ngưỡng 20% đặt trước, quy tắc vẫn chọn 224. Phân tích bổ sung sau thực nghiệm với ngưỡng 15% và tối đa 2 pp giảm validation cho thấy FT192 đáp ứng cả hai, là ứng viên ưu tiên tốc độ. Chưa có xác nhận độc lập hoặc benchmark trên điện thoại.
