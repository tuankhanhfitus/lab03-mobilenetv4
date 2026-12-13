# Resolution reduction — Nguyễn Tuấn Khanh

Status: Full evaluation

Validation-selected resolution: **224 × 224**. Test was not used for selection.

| Input | Test Accuracy (%) | Test Macro-F1 (%) | Params | Conv+Linear MACs (M) | Mean latency (ms) | P95 (ms) | Images/s | ΔAcc (pp) | Latency reduction (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 224² | 80.21 | 79.97 | 2540421 | 184.773 | 7.845 | 9.408 | 127.47 | +0.00 | +0.00 |
| 192² | 78.06 | 77.76 | 2540421 | 136.090 | 6.678 | 8.062 | 149.74 | -2.15 | +14.87 |
| 160² | 74.03 | 73.56 | 2540421 | 94.897 | 5.714 | 6.809 | 175.01 | -6.19 | +27.17 |
| 128² | 63.29 | 62.69 | 2540421 | 61.193 | 4.879 | 5.871 | 204.95 | -16.93 | +37.81 |

Latency is CPU FP32 batch-1 forward only, synthetic tensors, no image decode or preprocessing. MACs count Conv2d and Linear only, not all operators. The same checkpoint is used at all resolutions. No claim about mobile latency. See config.json and raw timings. A failed improvement is a valid outcome.

## Current evaluation and recommendation

The current evaluation uses a minimum 15% CPU latency reduction and a maximum 2-percentage-point validation accuracy loss, considered after observing results. FT192 meets both in the matched-budget adaptation run; no smaller resize-only input qualifies. FT192 is the recommended speed-oriented candidate, pending independent confirmation. The original configuration and saved selection remain unchanged. See [threshold analysis](../../threshold-analysis/seed42-cpu/report.md).
