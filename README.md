# Lab 03 Â· MobileNetV4 â€” Accuracyâ€“Latency Trade-off

NhÃ³m 09 Â· HCMUS. Option 2: Model Improvement. CÃ¢u há»i nghiÃªn cá»©u chÃ­nh: giáº£m Ä‘á»™ phÃ¢n giáº£i káº¿t há»£p fine-tuning cÃ³ thá»ƒ giáº£m chi phÃ­ tÃ­nh toÃ¡n vÃ  thá»i gian suy luáº­n mÃ  váº«n giá»¯ cháº¥t lÆ°á»£ng phÃ¢n loáº¡i hay khÃ´ng?

[Paper ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5647_ECCV_2024_paper.php) Â· [BÃ¡o cÃ¡o IEEE cáº­p nháº­t](reports/Lab03_MobileNetV4_IEEE.pdf) Â· [HÆ°á»›ng dáº«n demo](docs/demo_resolution.md)

## ThÃ nh viÃªn vÃ  tá»· lá»‡ Ä‘Ã³ng gÃ³p

| ThÃ nh viÃªn | MSSV | Vai trÃ² | Tá»· lá»‡ Ä‘Ã³ng gÃ³p (Ä‘á» xuáº¥t) |
|---|---|---|---:|
| DÆ°Æ¡ng ChÃ¢u PhÃ¡t | 24127480 | PhÃ¢n tÃ­ch paper, UIB, Mobile MQA, NAS, kiáº¿n trÃºc vÃ  hiá»‡u nÄƒng | 33,33% |
| LÃª VÄƒn Quá»‘c KhÃ¡nh | 24127418 | Pipeline, checkpoint Ä‘á»‘i chá»©ng, split vÃ  Ä‘Ã¡nh giÃ¡ ImageNetV2/Pet | 33,33% |
| Nguyá»…n Tuáº¥n Khanh | 24127415 | Resize-only, fine-tuning theo resolution, benchmark, kiá»ƒm chá»©ng vÃ  phÃ¢n tÃ­ch trade-off | 33,33% |
| **Tá»•ng cá»™ng** | | | **100%** |

Tá»· lá»‡ trÃªn lÃ  Ä‘á» xuáº¥t dá»±a trÃªn pháº¡m vi cÃ´ng viá»‡c cá»§a hÆ°á»›ng nghiÃªn cá»©u cáº­p nháº­t, cáº§n Ä‘Æ°á»£c cÃ¡c thÃ nh viÃªn thá»‘ng nháº¥t trÆ°á»›c khi ná»™p chÃ­nh thá»©c. ÄÃ¢y khÃ´ng pháº£i sá»‘ liá»‡u Ä‘o thá»i gian lÃ m viá»‡c hay tá»· lá»‡ tÃ­nh tá»« sá»‘ commit.

## Káº¿t quáº£

ImageNetV2 MatchedFrequency: 6.096/10.000 = 60,96% Top-1; khÃ´ng pháº£i cÃ¹ng táº­p ImageNet-1K cá»§a paper (73,8%). Pet: 37 lá»›p, 2.944 train, 736 val, 3.669 test. CÃ¹ng checkpoint paired baseline seed42, cÃ¹ng split vÃ  mapping lá»›p.

### Giai Ä‘oáº¡n 1 â€” resize-only

| Size | Test Acc (%) | Macro-F1 (%) | MACs (M) | Latency (ms) |
|---:|---:|---:|---:|---:|
|224|80.21|79.97|184.77|7.845|
|192|78.06|77.76|136.09|6.678|
|160|74.03|73.56|94.90|5.714|
|128|63.29|62.69|61.19|4.879|

### Giai Ä‘oáº¡n 2 â€” thÃªm 5 epoch fine-tuning, cÃ¹ng ngÃ¢n sÃ¡ch

| Size | Val Acc (%) | Test Acc (%) | Macro-F1 (%) | MACs (M) | Latency (ms) | P95 (ms) | Images/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
|224|89.54|85.64|85.43|184.77|8.288|9.810|120.65|
|192|88.04|85.64|85.44|136.09|6.921|7.958|144.49|
|160|86.01|82.86|82.55|94.90|6.119|7.307|163.41|

![Accuracyâ€“latency](results/low-resolution/seed42-cpu/accuracy_latency.png)

192 giá»¯ nguyÃªn Test Accuracy quan sÃ¡t Ä‘Æ°á»£c (3.142/3.669), giáº£m latency 16,50%, MACs 26,35% vÃ  tÄƒng throughput 19,76% so vá»›i FT224. Parameters giá»¯ nguyÃªn 2.540.421. 160 nhanh hÆ¡n 26,17% nhÆ°ng Val Accuracy giáº£m 3,53 pp. NgÆ°á»¡ng Ä‘áº·t trÆ°á»›c: Val Accuracy giáº£m tá»‘i Ä‘a 2 pp vÃ  latency giáº£m Ã­t nháº¥t 20%. KhÃ´ng cáº¥u hÃ¬nh tháº¥p hÆ¡n nÃ o Ä‘áº¡t cáº£ hai; lá»±a chá»n validation váº«n lÃ  224. KhÃ´ng Ä‘á»•i ngÆ°á»¡ng sau khi xem test. 192 lÃ  Ä‘iá»ƒm trade-off Ä‘Ã¡ng tháº£o luáº­n, khÃ´ng pháº£i cáº¥u hÃ¬nh Ä‘Æ°á»£c chá»n theo quy táº¯c. Hai lÆ°á»£t Ä‘o timing riÃªng biá»‡t, khÃ´ng gá»™p. CPU FP32 batch 1, 8 threads, 3 vÃ²ng Ã— 100 lÆ°á»£t sau 20 warmup má»—i vÃ²ng; chá»‰ forward tensor tá»•ng há»£p, khÃ´ng gá»“m preprocessing. MACs chá»‰ Conv2d + Linear. Má»™t seed, má»™t mÃ¡y, chÆ°a Ä‘o Ä‘iá»‡n thoáº¡i.

### ThÃ­ nghiá»‡m bá»• sung â€” Random Erasing

| PhÆ°Æ¡ng phÃ¡p | Clean Acc | Masked Acc | Clean Macro-F1 | Masked Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline |80.21%|59.77%|79.97%|59.44%|
| Random Erasing |79.01%|64.40%|78.61%|64.16%|

KhÃ´ng quy káº¿t cáº£i thiá»‡n tá»‘c Ä‘á»™ cho Random Erasing.

## CÃ i Ä‘áº·t vÃ  kiá»ƒm chá»©ng (CMD, tá»« repo root)

```cmd
python -m pip install -r requirements.txt
python -m pip install matplotlib
python scripts/verify_resolution_results.py results/resolution/seed42-cpu
python scripts/verify_resolution_results.py results/low-resolution/seed42-cpu
python scripts/check_results.py --imagenet results/imagenetv2 --pet results/random-erasing/seed42
```

Hai lá»‡nh verify má»›i khÃ´ng cáº§n dataset hoáº·c checkpoint. TÃ­nh láº¡i Accuracy, Macro-F1, timing tá»« CSV; kiá»ƒm tra danh tÃ­nh áº£nh, nhÃ£n, sá»‘ máº«u vÃ  hash checkpoint náº¿u cÃ³. KhÃ´ng pháº£i cháº¡y láº¡i inference. DÃ¹ng cÃ¡c script cÅ© cho ImageNetV2/Random Erasing náº¿u cÃ¡c artifact cÅ© Ä‘áº§y Ä‘á»§.

## TÃ¡i láº­p

Chuáº©n bá»‹ `data/pet`, `results/random-erasing/seed42/split.csv` vÃ  `runs/pet-comparison-seed42/baseline.pt`. Baseline pháº£i cÃ³ 37 lá»›p vÃ  hash khá»›p nguá»“n bÃ n giao Ä‘á»™c láº­p; khÃ´ng dÃ¹ng checkpoint smoke. Káº¿t quáº£ hiá»‡n cÃ³ khÃ´ng ghi Ä‘Ã¨, chá»n output má»›i:

```cmd
python scripts/eval_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/resolution-smoke-new --threads 8 --smoke
python scripts/eval_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --sha256 6f282237a3e90e705cd742bcd7aa058c80284a490bc2805349e2c6827056539f --output runs/resolution-repeat --threads 8
python scripts/train_low_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/lowres-smoke-new --threads 8 --smoke
python scripts/train_low_resolution.py --checkpoint runs/pet-comparison-seed42/baseline.pt --output runs/lowres-repeat --threads 8
```

Giai Ä‘oáº¡n 2 máº·c Ä‘á»‹nh Ä‘á»‘i chiáº¿u `results/resolution/seed42-cpu/config.json`; cÃ³ thá»ƒ dÃ¹ng `--reference` cho lÆ°á»£t má»›i. 5 epoch má»—i nhÃ¡nh, AdamW lr 1e-4, weight decay .01, batch 32, seed 42. Smoke khÃ´ng dÃ¹ng lÃ m káº¿t quáº£.

## TÃ i liá»‡u vÃ  checkpoint

- [PhÃ¢n tÃ­ch paper](docs/paper-notes.md), [baseline](docs/baseline.md), [resize-only](docs/resolution.md), [fine-tuning](docs/low_resolution.md), [káº¿t quáº£ vÃ  Ä‘Ã³ng gÃ³p](reports/low_resolution.md).
- [Checkpoint cÅ© (Baseline vÃ  Random Erasing)](https://drive.google.com/drive/folders/1rKfIGe59WNMX_9EmM_8iMgBHr-yXoISv).
- [Checkpoint Fine-tuning â€” Low-Resolution-Finetuning-Seed42](https://drive.google.com/drive/folders/1CiYZ080-kVPGt2QQPIQJTnst7gpqf4C8).
  
| Checkpoint | Vai trÃ² | Táº£i xuá»‘ng |
|---|---|---|
| `finetuned_224.pt` | Äá»‘i chá»©ng fine-tuning 224 Ã— 224 | [Google Drive](https://drive.google.com/file/d/1YAf-ocoydX0fUlD4VS89DFGFOeAYp_9k/view) |
| `finetuned_192.pt` | Fine-tuning 192 Ã— 192 | [Google Drive](https://drive.google.com/file/d/1BsbG8OQupMAgTg0Dv18rTHIF3di4IheJ/view) |
| `finetuned_160.pt` | Fine-tuning 160 Ã— 160 | [Google Drive](https://drive.google.com/file/d/13TTFAIHXhR1Df94Svwltnicp2NnD9UmC/view) |

LÆ°u cÃ¡c checkpoint táº¡i `results/low-resolution/seed42-cpu/` náº¿u cáº§n kiá»ƒm chá»©ng hoáº·c suy luáº­n láº¡i. Äá»‘i chiáº¿u SHA-256 sau khi táº£i vá»›i `results/low-resolution/seed42-cpu/config.json`. Ba file Ä‘Ã£ Ä‘Æ°á»£c xÃ¡c nháº­n cÃ³ trÃªn Drive; chÆ°a kiá»ƒm chá»©ng láº¡i ná»™i dung táº£i xuá»‘ng báº±ng SHA-256.
- KhÃ´ng commit `.pt`, dataset, `.venv`. Video cÅ© lÃ  Random Erasing; quay video má»›i theo `docs/demo_resolution.md` trÆ°á»›c khi ná»™p.

