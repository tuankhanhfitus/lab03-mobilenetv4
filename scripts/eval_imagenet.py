import argparse
import os
from collections import Counter
from pathlib import Path

import timm
import torch
from timm.data import ImageNetInfo
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from lab_utils import device_for_run, load_pretrained, logits_for, run_metadata, write_csv, write_json


FORMATS = {
    "imagenet1k": ("ImageNet-1K ILSVRC 2012 validation", 50, "https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php"),
    "imagenetv2": ("ImageNetV2 MatchedFrequency", 10, "https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c"),
}


def class_indices(dataset, dataset_format, synsets):
    # ImageNetV2 folders encode integer indices; ImageFolder sorts their names as text.
    expected = {str(index): index for index in range(len(synsets))}
    if dataset_format == "imagenet1k":
        expected = {synset: index for index, synset in enumerate(synsets)}
    if set(dataset.classes) != set(expected):
        missing = sorted(set(expected) - set(dataset.classes))
        unexpected = sorted(set(dataset.classes) - set(expected))
        raise ValueError(f"Dataset does not match checkpoint classes. Missing: {missing[:5]}. Unexpected: {unexpected[:5]}")
    counts = Counter(dataset.targets)
    expected_count = FORMATS[dataset_format][1]
    if any(counts[index] != expected_count for index in range(len(synsets))):
        raise ValueError(f"Expected {expected_count} images in each class of {dataset_format}")
    return [expected[name] for name in dataset.classes]


@torch.inference_mode()
def evaluate(model, loader, device, classes):
    model.eval()
    predictions = []
    for images, _ in loader:
        predictions.extend(logits_for(model, images, device, classes).argmax(1).cpu().tolist())
        if len(predictions) % 2048 == 0:
            print(f"Evaluated {len(predictions)} images", flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Evaluate the pinned MobileNetV4 checkpoint at 224 px")
    parser.add_argument("--data", type=Path, required=True, help="Extracted validation directory containing class folders")
    parser.add_argument("--dataset", choices=FORMATS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Local copy of the pinned safetensors file")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Evaluate 32 images for a pipeline check")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")

    device = device_for_run(args.threads)
    model, config = load_pretrained(args.weights)
    model.to(device, memory_format=torch.channels_last)
    info = ImageNetInfo("imagenet-1k")
    synsets = info.label_names()
    names = info.label_descriptions()
    dataset = ImageFolder(args.data, transform=timm.data.create_transform(**config, is_training=False))
    mapping = class_indices(dataset, args.dataset, synsets)
    selected = dataset
    if args.smoke:
        first_by_class = {target: index for index, (_, target) in reversed(list(enumerate(dataset.samples)))}
        selected = Subset(dataset, sorted(first_by_class.values())[:32])
    loader = DataLoader(selected, batch_size=args.batch_size, pin_memory=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    name, _, source = FORMATS[args.dataset]
    write_json(args.output / "config.json", {
        **run_metadata(device, config), "dataset": name, "dataset_source": source,
        "batch_size": args.batch_size, "smoke": args.smoke, "classes": len(synsets),
    })
    print(f"{name}: {len(selected)} images on {device} with {args.threads} CPU threads", flush=True)
    predictions = evaluate(model, loader, device, len(synsets))
    rows = []
    indices = selected.indices if args.smoke else range(len(dataset))
    for index, predicted in zip(indices, predictions, strict=True):
        path, folder_id = dataset.samples[index]
        target = mapping[folder_id]
        rows.append((Path(path).relative_to(args.data).as_posix(), target, synsets[target], names[target],
                     predicted, synsets[predicted], names[predicted], int(predicted == target)))
    columns = ("image", "target", "target_synset", "target_name", "prediction", "prediction_synset",
               "prediction_name", "correct")
    total = len(rows)
    correct = sum(row[-1] for row in rows)
    accuracy = correct / total
    write_csv(args.output / "predictions.csv", columns, rows)
    examples = [row for row in rows if row[-1]][:5] + [row for row in rows if not row[-1]][:5]
    write_csv(args.output / "examples.csv", columns, examples)
    write_csv(args.output / "metrics.csv", ("dataset", "samples", "correct", "accuracy"),
              [(name, total, correct, accuracy)])
    print(f"Top-1: {correct}/{total} = {accuracy:.4%}", flush=True)


if __name__ == "__main__":
    main()
