import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_scores(metrics, targets, predictions, labels=None):
    correct = sum(target == prediction for target, prediction in zip(targets, predictions, strict=True))
    if len(targets) != int(metrics["samples"]) or correct != int(metrics["correct"]):
        raise ValueError("Sample or correct count differs from predictions")
    accuracy = correct / len(targets)
    if not math.isclose(accuracy, float(metrics["accuracy"]), abs_tol=1e-12):
        raise ValueError("Top-1 differs from predictions")
    if labels is None:
        return
    true_counts = Counter(targets)
    pred_counts = Counter(predictions)
    hits = Counter(target for target, pred in zip(targets, predictions) if target == pred)
    denominators = [true_counts[label] + pred_counts[label] for label in labels]
    f1 = sum(2 * hits[label] / count for label, count in zip(labels, denominators) if count) / len(labels)
    if not math.isclose(f1, float(metrics["macro_f1"]), abs_tol=1e-12):
        raise ValueError("Macro-F1 differs from predictions")


def check_imagenet(path):
    metric, = read_csv(path / "metrics.csv")
    rows = read_csv(path / "predictions.csv")
    if len({row["image"] for row in rows}) != len(rows):
        raise ValueError("ImageNet predictions contain duplicate images")
    targets = [int(row["target"]) for row in rows]
    predictions = [int(row["prediction"]) for row in rows]
    if any(target < 0 or target >= 1000 for target in targets + predictions):
        raise ValueError("ImageNet predictions contain an invalid class index")
    if metric["dataset"] == "ImageNetV2 MatchedFrequency":
        if any(int(Path(row["image"]).parts[0]) != target for row, target in zip(rows, targets)):
            raise ValueError("ImageNetV2 target index differs from numeric folder name")
    else:
        if any(Path(row["image"]).parts[0] != row["target_synset"] for row in rows):
            raise ValueError("ImageNet-1K target synset differs from folder name")
    check_scores(metric, targets, predictions)
    return metric


def check_pet(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    split = read_csv(path / "split.csv")
    class_names = config["classes"]
    labels = range(len(class_names))
    if len({row["image"] for row in split}) != len(split):
        raise ValueError("There is a duplicate image in the Pet split manifest")
    variant = config.get("variant", "both")
    variants = ("baseline", "random_erasing") if variant == "both" else (variant,)
    expected = [(model, condition) for model in variants for condition in ("clean", "masked")]
    metric_rows = read_csv(path / "metrics.csv")
    metrics = {(row["variant"], row["condition"]): row for row in metric_rows}
    if len(metric_rows) != len(expected) or set(metrics) != set(expected):
        raise ValueError("Expected one metric row per Pet model and condition")
    groups = {key: [] for key in expected}
    for row in read_csv(path / "predictions.csv"):
        groups[row["variant"], row["condition"]].append(row)
    test_labels = {row["index"]: (row["image"], row["class_id"]) for row in split if row["split"] == "test"}
    paired = {}
    for key, rows in groups.items():
        observed = {row["test_index"]: (row["image"], row["class_id"]) for row in rows}
        if len(observed) != len(rows) or observed != test_labels:
            raise ValueError(f"{key} test inputs differ from the split manifest")
        truth = [int(row["class_id"]) for row in rows]
        predictions = [int(row["prediction_id"]) for row in rows]
        if any(label not in labels for label in truth + predictions):
            raise ValueError(f"{key} contains an invalid class index")
        if any(row["label"] != class_names[target] or row["prediction"] != class_names[pred]
               for row, target, pred in zip(rows, truth, predictions, strict=True)):
            raise ValueError(f"{key} class names and indices disagree")
        check_scores(metrics[key], truth, predictions, labels)
        paired[key] = {row["test_index"]: target == pred for row, target, pred in zip(rows, truth, predictions)}
    deltas = {}
    for condition in ("clean", "masked") if variant == "both" else ():
        base = metrics["baseline", condition]
        erased = metrics["random_erasing", condition]
        base_hits = paired["baseline", condition]
        erased_hits = paired["random_erasing", condition]
        deltas[condition] = {
            "top1_pp": 100 * (float(erased["accuracy"]) - float(base["accuracy"])),
            "macro_f1_pp": 100 * (float(erased["macro_f1"]) - float(base["macro_f1"])),
            "baseline_only_correct": sum(base_hits[idx] and not erased_hits[idx] for idx in test_labels),
            "random_erasing_only_correct": sum(erased_hits[idx] and not base_hits[idx] for idx in test_labels),
        }
    return {"splits": dict(Counter(row["split"] for row in split)), "metrics": metric_rows, "deltas": deltas}


def main():
    parser = argparse.ArgumentParser(description="Recompute Lab 3 metrics from per-image predictions")
    parser.add_argument("--imagenet", type=Path, required=True)
    parser.add_argument("--pet", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"imagenet": check_imagenet(args.imagenet), "pet": check_pet(args.pet)}, indent=2))


if __name__ == "__main__":
    main()
