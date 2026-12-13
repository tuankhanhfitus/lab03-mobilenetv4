# Low-resolution adaptation

Status: complete; validation-selected size: 224

| Variant | Size | Test Acc (%) | Macro-F1 (%) | Params | MACs | Latency (ms) | P95 (ms) | Images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| resize | 224 | 80.21 | 79.97 | 2540421 | 184772928 | 8.220 | 9.905 | 121.66 |
| resize | 192 | 78.06 | 77.76 | 2540421 | 136090112 | 7.125 | 8.953 | 140.36 |
| resize | 160 | 74.03 | 73.56 | 2540421 | 94896960 | 6.128 | 7.206 | 163.18 |
| finetune | 224 | 85.64 | 85.43 | 2540421 | 184772928 | 8.288 | 9.810 | 120.65 |
| finetune | 192 | 85.64 | 85.44 | 2540421 | 136090112 | 6.921 | 7.958 | 144.49 |
| finetune | 160 | 82.86 | 82.55 | 2540421 | 94896960 | 6.119 | 7.307 | 163.41 |

Compare fine-tuned low-resolution branches with equally fine-tuned 224 control. Selection uses validation only. CPU FP32 batch-1 forward timing excludes preprocessing. Smoke results are not evidence.

## Supplementary post-hoc sensitivity analysis

The original 20% latency rule and saved configuration remain unchanged. A separate exploratory 15% rule (with maximum validation accuracy loss of 2 pp) identifies FT192 in the matched-budget adaptation run, while no smaller resize-only input qualifies. This threshold was considered after the results were known and requires independent confirmation. See [threshold analysis](../../threshold-analysis/seed42-cpu/report.md).
