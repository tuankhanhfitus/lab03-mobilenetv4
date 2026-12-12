# Results and Discussion — Input Resolution Reduction

**Trạng thái: chưa chạy thí nghiệm trên checkpoint và dữ liệu thật.**

## Research question

Can reducing the input resolution of MobileNetV4-Conv-Small decrease inference latency and computational cost while retaining acceptable breed classification accuracy?

## Proposed method

We keep the 37-class classifier and all model weights unchanged and vary the input resolution (224, 192, 160 and 128). The original paired-run baseline checkpoint and its recorded Oxford-IIIT Pet split are used for all configurations. The deterministic resize and center crop preserve approximately the same crop fraction across resolutions. We select a candidate using validation only, then report test outcomes. This study evaluates resolution reduction, not a newly invented network architecture or an improvement to Random Erasing.

## Experimental setup

CPU, FP32, batch size 1 for timing; batch size 32 for classification metrics; 20 warm-up passes and 100 timed passes per configuration in each of three rounds. Report the actual CPU, library versions and thread count in config.json. Report Conv2d/Linear MACs with an explicit counting convention, and distinguish forward latency from end-to-end latency. Do not compare directly with mobile latency in the paper.

| Input | Test accuracy | Macro-F1 | Parameters | MACs | Mean latency | P95 | Throughput |
|---|---|---|---|---|---|---|---|
| 224 × 224 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 192 × 192 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 160 × 160 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 128 × 128 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

The previously reported paired baseline (224, clean test) was 80.21% Top-1 and 79.97% Macro-F1. This is a reference check, not a newly measured sweep result. The full sweep must generate its own metrics.

## Analysis to complete after running

Use the generated `results/resolution/seed42-cpu/report.md`, `metrics.csv`, and `accuracy_latency.png` to report:

- The validation-selected input size and the criteria fixed before looking at test outcomes.
- Accuracy difference in percentage points, MAC reduction (%) and latency reduction (%) relative to 224.
- Whether the test accuracy–latency trade-off is acceptable, including failures. Parameter count is expected to be constant because architecture and weights do not change.
- Why fewer spatial positions can lower arithmetic work but do not guarantee a proportional latency reduction (memory traffic, implementation and hardware effects).
- Limitations: one dataset, one fixed checkpoint, CPU measurement, synthetic tensors for forward timing, no mobile benchmark; smaller images can lose fine-grained details.

## Conclusion

Pending measurements. No measured speedup or retained accuracy is claimed at this stage.
