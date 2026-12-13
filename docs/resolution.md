# M3 — Nguyễn Tuấn Khanh (24127415): tối ưu độ phân giải

## Mục tiêu

Kiểm tra liệu giảm độ phân giải đầu vào có giảm MACs và thời gian suy luận của MobileNetV4-Conv-Small mà vẫn giữ chất lượng phân loại giống chó mèo hay không. Đây là hướng mới liên kết Accuracy–Latency của paper MobileNetV4 với bài toán Pet. Không ghi đè thí nghiệm Random Erasing trước đó.

## Bàn giao từ M2 (Lê Văn Quốc Khánh)

- `baseline.pt` **thuộc lượt chạy cặp seed42**, 37 lớp, không phải baseline chạy riêng (78,30%) hoặc pretrained 1.000 lớp. Nhận SHA-256 tham chiếu của chính checkpoint này từ M2. Có thể lấy file từ Google Drive checkpoint của nhóm (xem README gốc); xác nhận tên và hash trước khi đo.
- `results/random-erasing/seed42/split.csv` nguyên bản, mapping lớp, và dataset đầy đủ. Mã nhận CSV có tên ảnh, chỉ số lớp zero-based và tập train/validation/test. Nếu header khác, dùng `--image-col`, `--label-col`, `--split-col` để chỉ rõ. Không tự chia lại dữ liệu hoặc tự sắp lại thứ tự lớp.
- Benchmark dùng chung và thông số môi trường từ M2. Script M3 có benchmark dự phòng độc lập để chạy toàn bộ sweep bằng một lệnh; nhóm cần thống nhất quy ước MACs và protocol với M2 trước khi đưa vào cùng một bảng.

## Thiết lập

Sao chép các thư mục trong patch vào repo, không thay file Random Erasing. Chạy tại thư mục gốc trong PowerShell, với môi trường Python đã dùng trong Lab 03:

```powershell
python -m pip install -r requirements.txt
python -m pip install matplotlib
python -m unittest discover -s tests -p test_eval_resolution.py -v
```

Đặt checkpoint đúng lượt chạy vào `data/checkpoints/baseline_seed42.pt` (đây là tên địa phương đề xuất). Dataset có thể ở `data/pet/images` hoặc `data/pet/oxford-iiit-pet/images`. Dùng `--data` nếu khác. Kiểm tra:

```powershell
Get-FileHash data/checkpoints/baseline_seed42.pt -Algorithm SHA256
Get-Content results/random-erasing/seed42/split.csv -TotalCount 3
```

Đối chiếu hash với hash M2 đã bàn giao; không sử dụng hash mới tính như bằng chứng độc lập về nguồn gốc. Mã nạp checkpoint theo định dạng state_dict PyTorch, kiểm tra nghiêm ngặt tất cả key. Nếu checkpoint có định dạng khác, không tắt `strict=True` hoặc bỏ `weights_only=True`; cần điều chỉnh với M2.

## 1. Smoke test

```powershell
python scripts/eval_resolution.py --checkpoint data/checkpoints/baseline_seed42.pt --output runs/resolution-smoke --threads 8 --smoke
```

Chỉ chạy 2 ảnh mỗi lớp trên val/test, đo 3 lần mỗi kích thước. Không dùng số liệu này cho báo cáo. Tên output phải chưa tồn tại.

## 2. Full evaluation

```powershell
$hash = Read-Host 'Nhap SHA256 baseline cap seed42 do M2 ban giao'
python scripts/eval_resolution.py --checkpoint data/checkpoints/baseline_seed42.pt --sha256 $hash --output results/resolution/seed42-cpu --threads 8
```

Cùng một checkpoint và split cũ, không fine-tune lại trong giai đoạn đầu. Kích thước 224, 192, 160, 128. Resize cạnh ngắn lần lượt 256, 219, 183, 146 (xấp xỉ crop fraction 0,875), bicubic + center crop + normalize theo ImageNet. Không dùng Random Erasing hoặc mask ở đánh giá mới. Chất lượng đo trên ảnh thật, batch 32. Timing CPU FP32 batch 1 trên tensor tổng hợp, 20 warmup + 100 lượt đo mỗi cấu hình, 3 vòng đổi thứ tự theo seed 42. Không tính thời gian đọc ảnh, preprocessing, truyền dữ liệu. MACs chỉ Conv2d và Linear, gồm grouped/depthwise; không tính BN, pooling, bias, activation và toán tử khác. 1 MAC là 1 phép nhân tích lũy; không so trực tiếp với số FLOPs hoặc MACs khác quy ước.

### Chọn phương án

Mặc định chấp nhận giảm tối đa 2 điểm phần trăm Top-1 validation và latency giảm tối thiểu 20% so với 224, chọn latency nhỏ nhất trong số phương án đạt yêu cầu. Nếu không có, giữ 224. Ngưỡng là giả thuyết/tiêu chí đề xuất, không phải quy định giảng viên. Khóa lựa chọn trước khi đánh giá test, báo cáo cả bốn cấu hình nhưng không chọn lại bằng test. Giữ Macro-F1 như chỉ số bổ sung. Nếu cần fine-tune kích thước nhỏ, triển khai thí nghiệm riêng, lựa chọn dựa trên validation, giữ cùng điều kiện huấn luyện và so với 224; không dùng test để điều chỉnh.

### Kiểm tra 224

Kết quả cũ của paired baseline: val 627/736, clean test 2943/3669. Mã mặc định dừng nếu số đúng không khớp. Sai khác có thể do checkpoint, mapping hoặc môi trường; cần điều tra. Cờ `--allow-reference-mismatch` chỉ phục vụ chẩn đoán và output bị đánh dấu, không phải bằng chứng báo cáo. Kiểm tra cả Macro-F1 79,97% trên test và SHA-256 khi nghiệm thu. Nếu có dự đoán gốc, đối chiếu từng ảnh.

## 3. Đọc kết quả

```powershell
Import-Csv results/resolution/seed42-cpu/metrics.csv | Format-Table -AutoSize
Get-Content results/resolution/seed42-cpu/config.json
Get-Content results/resolution/seed42-cpu/report.md
```

- `config.json`: nguồn checkpoint, split, lớp, thiết lập, trạng thái, lựa chọn validation.
- `metrics.csv`: chất lượng + hiệu năng cho val/test mỗi kích thước.
- `predictions.csv`: từng ảnh, nhãn thật, dự đoán; kiểm tra độc lập được.
- `timings.csv`: thời gian từng lượt đo; tính lại latency, p95 và throughput.
- `accuracy_latency.png`: biểu đồ đánh đổi (cần matplotlib).
- `report.md`: bảng số liệu thực tế tự sinh. Chỉ dùng khi `status=complete`, hash đúng, kiểm tra mapping và split đạt.

## 4. Bàn giao cho nhóm

Nộp script, tests, `docs/resolution.md`, thư mục kết quả full đã xác minh, báo cáo đã điền số liệu thật và video demo. Không commit ảnh, checkpoint, thư mục venv. Không tuyên bố tăng tốc thiết bị di động: chỉ đo trên CPU máy chạy. Không tuyên bố đã có cải tiến nếu test không đạt mục tiêu.


## Phân tích ngưỡng bổ sung sau thực nghiệm

Phân tích bổ sung sau thực nghiệm (post-hoc): giữ mức giảm Validation Accuracy tối đa 2 pp, khảo sát ngưỡng giảm latency ít nhất 15%. FT192 đạt cả hai (1,49 pp; 16,50%); FT160 không đạt validation (3,53 pp). FT192 là ứng viên đề xuất nếu ưu tiên tốc độ theo ngưỡng bổ sung; FT224 vẫn là lựa chọn theo tiêu chí 20% đặt trước. Giai đoạn resize-only không có cấu hình nhỏ hơn đạt cả hai ngay cả ở ngưỡng 15%. Đây là phân tích trên kết quả đã biết, chưa được xác nhận độc lập; không thay đổi config, checkpoint, CSV hoặc kết quả chọn trước.
