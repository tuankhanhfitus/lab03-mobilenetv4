# Lab 03 · MobileNetV4 — Accuracy–Latency Trade-off

Nhóm 09 · HCMUS. Option 2: Model Improvement. Câu hỏi nghiên cứu chính: giảm độ phân giải kết hợp fine-tuning có thể giảm chi phí tính toán và thời gian suy luận mà vẫn giữ chất lượng phân loại hay không?

[Paper ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php) · [Báo cáo IEEE cập nhật](reports/Lab03_MobileNetV4_IEEE.pdf) · [Hướng dẫn demo](docs/demo_resolution.md)

## Thành viên và tỷ lệ đóng góp

| Thành viên | MSSV | Vai trò | Tỷ lệ đóng góp (đề xuất) |
|---|---|---|---:|
| Dương Châu Phát | 24127480 | Phân tích paper, UIB, Mobile MQA, NAS, kiến trúc và hiệu năng | 33,33% |
| Lê Văn Quốc Khánh | 24127418 | Pipeline, checkpoint đối chứng, split và đánh giá ImageNetV2/Pet | 33,33% |
| Nguyễn Tuấn Khanh | 24127415 | Resize-only, fine-tuning theo resolution, benchmark, kiểm chứng và phân tích trade-off | 33,33% |
| **Tổng cộng** | | | **100%** |

Tỷ lệ trên là đề xuất dựa trên phạm vi công việc của hướng nghiên cứu cập nhật, cần được các thành viên thống nhất trước khi nộp chính thức. Đây không phải số liệu đo thời gian làm việc hay tỷ lệ tính từ số commit.

## Kết quả

ImageNetV2 MatchedFrequency: 6.096/10.000 = 60,96% Top-1; không phải cùng tập ImageNet-1K của paper (73,8%). Pet: 37 lớp, 2.944 train, 736 val, 3.669 test. Cùng checkpoint paired baseline seed42, cùng split và mapping lớp.

### Giai đoạn 1 — resize-only

| Size | Test Acc (%) | Macro-F1 (%) | MACs (M) | Latency (ms) |
|---:|---:|---:|---:|---:|
|224|80.21|79.97|184.77|7.845|
|192|78.06|77.76|136.09|6.678|
|160|74.03|73.56|94.90|5.714|
|128|63.29|62.69|61.19|4.879|

### Giai đoạn 2 — thêm 5 epoch fine-tuning, cùng ngân sách

| Size | Val Acc (%) | Test Acc (%) | Macro-F1 (%) | MACs (M) | Latency (ms) | P95 (ms) | Images/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
|224|89.54|85.64|85.43|184.77|8.288|9.810|120.65|
|192|88.04|85.64|85.44|136.09|6.921|7.958|144.49|
|160|86.01|82.86|82.55|94.90|6.119|7.307|163.41|

![Accuracy–latency](results/low-resolution/seed42-cpu/accuracy_latency.png)

192 giữ nguyên Test Accuracy quan sát được (3.142/3.669), giảm latency 16,50%, MACs 26,35% và tăng throughput 19,76% so với FT224. Parameters giữ nguyên 2.540.421. 160 nhanh hơn 26,17% nhưng Val Accuracy giảm 3,53 pp. Ngưỡng đặt trước: Val Accuracy giảm tối đa 2 pp và latency giảm ít nhất 20%. Không cấu hình thấp hơn nào đạt cả hai; lựa chọn validation vẫn là 224. Phân tích bổ sung sau thực nghiệm (post-hoc): giữ mức giảm Validation Accuracy tối đa 2 pp, khảo sát ngưỡng giảm latency ít nhất 15%. FT192 đạt cả hai (1,49 pp; 16,50%); FT160 không đạt validation (3,53 pp). FT192 là ứng viên đề xuất nếu ưu tiên tốc độ theo ngưỡng bổ sung; FT224 vẫn là lựa chọn theo tiêu chí 20% đặt trước. Giai đoạn resize-only không có cấu hình nhỏ hơn đạt cả hai ngay cả ở ngưỡng 15%. Đây là phân tích trên kết quả đã biết, chưa được xác nhận độc lập; không thay đổi config, checkpoint, CSV hoặc kết quả chọn trước. Hai lượt đo timing riêng biệt, không gộp. CPU FP32 batch 1, 8 threads, 3 vòng × 100 lượt sau 20 warmup mỗi vòng; chỉ forward tensor tổng hợp, không gồm preprocessing. MACs chỉ Conv2d + Linear. Một seed, một máy, chưa đo điện thoại.

Xem [phân tích ngưỡng 15%](results/threshold-analysis/seed42-cpu/report.md).

### Thí nghiệm bổ sung — Random Erasing

| Phương pháp | Clean Acc | Masked Acc | Clean Macro-F1 | Masked Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline |80.21%|59.77%|79.97%|59.44%|
| Random Erasing |79.01%|64.40%|78.61%|64.16%|

Không quy kết cải thiện tốc độ cho Random Erasing.

## Cài đặt và kiểm chứng (CMD, từ repo root)

```cmd
python -m pip install -r requirements.txt
python -m pip install matplotlib
python scripts/verify_resolution_results.py results/resolution/seed42-cpu
python scripts/verify_resolution_results.py results/low-resolution/seed42-cpu
python scripts/analyze_resolution_thresholds.py
python scripts/check_results.py --imagenet results/imagenetv2 --pet results/random-erasing/seed42
```

Hai lệnh verify mới không cần dataset hoặc checkpoint. Tính lại Accuracy, Macro-F1, timing từ CSV; kiểm tra danh tính ảnh, nhãn, số mẫu và hash checkpoint nếu có. Không phải chạy lại inference. Dùng các script cũ cho ImageNetV2/Random Erasing nếu các artifact cũ đầy đủ.

## Tái lập

Chuẩn bị `data/pet`, `results/random-erasing/seed42/split.csv` và `runs/pet-comparison-seed42/baseline.pt`. Baseline phải có 37 lớp và hash khớp nguồn bàn giao độc lập; không dùng checkpoint smoke. Kết quả hiện có không ghi đè, chọn output mới:

```cmd
python scripts/eval_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/resolution-smoke-new --threads 8 --smoke
python scripts/eval_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --sha256 6f282237a3e90e705cd742bcd7aa058c80284a490bc2805349e2c6827056539f --output runs/resolution-repeat --threads 8
python scripts/train_low_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/lowres-smoke-new --threads 8 --smoke
python scripts/train_low_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/lowres-repeat --threads 8
```

Giai đoạn 2 mặc định đối chiếu `results/resolution/seed42-cpu/config.json`; có thể dùng `--reference` cho lượt mới. 5 epoch mỗi nhánh, AdamW lr 1e-4, weight decay .01, batch 32, seed 42. Smoke không dùng làm kết quả.

## Tài liệu và checkpoint

- [Phân tích paper](docs/paper-notes.md), [baseline](docs/baseline.md), [resize-only](docs/resolution.md), [fine-tuning](docs/low_resolution.md), [kết quả và đóng góp](reports/low_resolution.md).
- [Checkpoint cũ (Baseline và Random Erasing)](https://drive.google.com/drive/folders/1rKfIGe59WNMX_9EmM_8iMgBHr-yXoISv).
- [Checkpoint Fine-tuning — Low-Resolution-Finetuning-Seed42](https://drive.google.com/drive/folders/1CiYZ080-kVPGt2QQPIQJTnst7gpqf4C8).
  
| Checkpoint | Vai trò | Tải xuống |
|---|---|---|
| `finetuned_224.pt` | Đối chứng fine-tuning 224 × 224 | [Google Drive](https://drive.google.com/file/d/1YAf-ocoydX0fUlD4VS89DFGFOeAYp_9k/view) |
| `finetuned_192.pt` | Fine-tuning 192 × 192 | [Google Drive](https://drive.google.com/file/d/1BsbG8OQupMAgTg0Dv18rTHIF3di4IheJ/view) |
| `finetuned_160.pt` | Fine-tuning 160 × 160 | [Google Drive](https://drive.google.com/file/d/13TTFAIHXhR1Df94Svwltnicp2NnD9UmC/view) |

Lưu các checkpoint tại `results/low-resolution/seed42-cpu/` nếu cần kiểm chứng hoặc suy luận lại. Đối chiếu SHA-256 sau khi tải với `results/low-resolution/seed42-cpu/config.json`. Ba file đã được xác nhận có trên Drive; chưa kiểm chứng lại nội dung tải xuống bằng SHA-256.
- Không commit `.pt`, dataset, `.venv`. Video cũ là Random Erasing; quay video mới theo `docs/demo_resolution.md` trước khi nộp.
