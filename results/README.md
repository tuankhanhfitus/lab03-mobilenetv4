# Experimental artifacts

- `resolution/seed42-cpu/`: resize-only sweep, 8 metric rows, 17,620 predictions, 1,200 timing samples.
- `low-resolution/seed42-cpu/`: matched-budget adaptation, 12 metric rows, 26,430 predictions, 1,800 timing samples, 15 training epochs.
- Preserve existing `imagenetv2/`, `pet-baseline/`, `random-erasing/seed42/` and legacy verification files.
- `verification.json` in each new directory recomputes stored predictions and timings. The fine-tuned checkpoint hashes were checked against the submitted ZIP; files themselves are excluded from repository patch.
- `config.json` records source checkpoint, split hash, environment, thresholds and selected size. Checkpoints must be shared separately. Both runs selected 224.
