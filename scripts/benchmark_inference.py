import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from statistics import mean, quantiles
from types import SimpleNamespace

import timm
import torch
from sklearn.metrics import f1_score
from torch.utils.data import Subset

from check_results import read_csv
from inference_benchmark import MAC_SCOPE, model_cost
from lab_utils import MODEL, run_metadata, write_csv, write_json
from run_random_erasing import CLASSES, evaluate, loader, prepare_data


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "random-erasing" / "seed42"
BASELINE_SIZE = 224
WARMUP = 20
ROUNDS = 3
METRIC_COLUMNS = (
    "input_size", "samples", "correct", "accuracy", "macro_f1", "parameters", "macs_per_image",
    "latency_ms_per_image", "latency_p95_ms", "throughput_images_per_sec",
)


@torch.inference_mode()
def benchmark_sizes(model, sizes, iterations, device):
    model.eval()
    generator = torch.Generator().manual_seed(42)
    inputs = {size: torch.randn((1, 3, size, size), generator=generator).contiguous(
        memory_format=torch.channels_last) for size in sizes}
    costs = {size: model_cost(model, (3, size, size), device) for size in sizes}
    durations = {size: [] for size in sizes}
    order = [sizes if round_index % 2 == 0 else sizes[::-1] for round_index in range(ROUNDS)]
    raw_rows = []
    for round_number, round_sizes in enumerate(order, 1):
        for size in round_sizes:
            image = inputs[size]
            for _ in range(WARMUP):
                logits = model(image)
            if logits.shape != (1, CLASSES):
                raise ValueError(f"Expected {CLASSES} logits at size {size}, got {tuple(logits.shape)}")
            for iteration in range(1, iterations + 1):
                start = time.perf_counter_ns()
                model(image)
                elapsed = time.perf_counter_ns() - start
                durations[size].append(elapsed)
                raw_rows.append((size, round_number, iteration, elapsed))
    rows = []
    for size in sizes:
        nanos = durations[size]
        parameters, macs = costs[size]
        rows.append({
            "input_size": size, "parameters": parameters, "macs_per_image": macs,
            "latency_ms_per_image": mean(nanos) / 1e6,
            "latency_p95_ms": quantiles(nanos, n=100, method="inclusive")[94] / 1e6,
            "throughput_images_per_sec": len(nanos) * 1e9 / sum(nanos),
        })
    return rows, raw_rows, order


def baseline_quality(model, data, reference, device):
    args = SimpleNamespace(data=data, split_seed=reference["split_seed"], seed=reference["seed"],
                           smoke=False, batch_size=reference["batch_size"])
    train, val, test, test_ids, records, classes, splits = prepare_data(args, reference["preprocessing"])
    if (classes != reference["classes"] or train.indices != reference["train_indices"]
            or val.indices != reference["validation_indices"] or test_ids != reference["test_indices"]):
        raise ValueError("Oxford-IIIT Pet splits or class order differ from the seed42 reference")
    archived_splits = [tuple(row[field] for field in ("split", "index", "image", "class_id", "class_name"))
                       for row in read_csv(REFERENCE / "split.csv")]
    if [tuple(map(str, row)) for row in splits] != archived_splits:
        raise ValueError("Oxford-IIIT Pet filenames or labels differ from the seed42 split manifest")

    print(f"Checking baseline on {len(test_ids)} clean test images at 224 px", flush=True)
    truth, predictions, correct = evaluate(model, loader(Subset(test, test_ids), args, device), device)
    accuracy = correct / len(truth)
    macro_f1 = f1_score(truth, predictions, labels=range(CLASSES), average="macro", zero_division=0)
    archived = {int(row["test_index"]): (row["image"], int(row["class_id"]), int(row["prediction_id"]))
                for row in read_csv(REFERENCE / "predictions.csv")
                if row["variant"] == "baseline" and row["condition"] == "clean"}
    differences = 0
    for idx, target, prediction in zip(test_ids, truth, predictions, strict=True):
        if (records[idx][0], target) != archived[idx][:2]:
            raise ValueError(f"Test filename or label differs from the seed42 prediction for index {idx}")
        differences += prediction != archived[idx][2]
    return {"samples": len(truth), "correct": correct, "accuracy": accuracy, "macro_f1": macro_f1}, {
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test_ids)},
        "matches_archived_split_and_label_order": True,
        "predictions_compared": len(test_ids), "different_predictions": differences,
        "quality_eval_batch_size": args.batch_size,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Oxford-IIIT Pet's paired seed42 baseline on CPU")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Paired seed42 baseline.pt")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--sizes", nargs="+", type=int, default=[BASELINE_SIZE], help="Square input sizes in pixels")
    parser.add_argument("--threads", type=int, default=4, help="Fixed number of PyTorch CPU threads")
    parser.add_argument("--iterations", type=int, default=100, help="Timed forwards per size per round")
    parser.add_argument("--data", type=Path, help="Optionally verify 224 px accuracy using real Pet test images")
    args = parser.parse_args()
    if min(args.sizes) < 1 or len(args.sizes) != len(set(args.sizes)) or args.threads < 1:
        parser.error("sizes must be positive and distinct, and threads must be positive")
    if args.iterations < 100:
        parser.error("iterations must be at least 100")
    if args.data is not None and BASELINE_SIZE not in args.sizes:
        parser.error("--data requires 224 px in --sizes")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    reference = json.loads((REFERENCE / "config.json").read_text(encoding="utf-8"))
    expected_hash = reference["inference_benchmark"]["checkpoint_sha256"]["baseline"]
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != expected_hash:
        parser.error("checkpoint SHA-256 does not match the paired seed42 baseline")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    model = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.to(device, dtype=torch.float32, memory_format=torch.channels_last).eval()

    print(f"Benchmarking {args.sizes} px on CPU with {args.threads} threads", flush=True)
    metrics, raw, order = benchmark_sizes(model, args.sizes, args.iterations, device)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "timings.csv", ("input_size", "round", "iteration", "elapsed_ns"), raw)
    write_json(args.output / "config.json", {
        "checkpoint_sha256": digest, "checkpoint_reference": "results/random-erasing/seed42",
        "dataset": reference["dataset"], "classes": reference["classes"],
        "split_seed": reference["split_seed"], "split_manifest": "results/random-erasing/seed42/split.csv",
        "environment": {**run_metadata(device, reference["preprocessing"]), "os": platform.platform(),
                        "interop_threads": torch.get_num_interop_threads()},
        "benchmark": {
            "dtype": "float32", "batch_size": 1, "input": "fixed random RGB tensor per size, seed 42",
            "memory_format": "channels_last", "warmup_per_size_per_round": WARMUP,
            "iterations_per_size_per_round": args.iterations, "rounds": ROUNDS, "round_order": order,
            "timing_scope": "model forward only on CPU", "clock": "time.perf_counter_ns",
            "mac_scope": MAC_SCOPE, "p95": "inclusive linear-interpolated percentile",
        },
    })
    if args.data is not None:
        scores, verification = baseline_quality(model, args.data, reference, device)
        next(row for row in metrics if row["input_size"] == BASELINE_SIZE).update(scores)
        write_json(args.output / "verification.json", verification)
        print(f"224 px clean: {scores['correct']}/{scores['samples']}, Top-1 {scores['accuracy']:.4%}, "
              f"Macro-F1 {scores['macro_f1']:.4%}, {verification['different_predictions']} changed predictions", flush=True)
    write_csv(args.output / "metrics.csv", METRIC_COLUMNS,
              ([row.get(column, "") for column in METRIC_COLUMNS] for row in metrics))
    for row in metrics:
        print(f"{row['input_size']} px: {row['parameters']:,} params, {row['macs_per_image']:,} MACs, "
              f"mean {row['latency_ms_per_image']:.2f} ms, P95 {row['latency_p95_ms']:.2f} ms, "
              f"{row['throughput_images_per_sec']:.2f} images/s", flush=True)


if __name__ == "__main__":
    main()
