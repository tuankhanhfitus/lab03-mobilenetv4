import argparse
import json
import os
import random
import time
from pathlib import Path

import timm
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import RandomErasing

from inference_benchmark import benchmark, model_cost, protocol
from lab_utils import device_for_run, load_pretrained, logits_for, run_metadata, write_csv, write_json


CLASSES = 37
VARIANTS = ("baseline", "random_erasing")
CONDITIONS = ("clean", "masked")
MASK_FRACTION = 0.25
ERASING = {"p": 0.25, "scale": (0.02, 0.20), "ratio": (0.3, 3.3), "value": 0}


class TrainingView(Dataset):
    def __init__(self, subset, erase, seed):
        self.subset = subset
        self.erase = RandomErasing(**ERASING) if erase else None
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.erase is not None:
            # Erasing must leave the shared crop and flip RNG stream untouched.
            erase_seed = self.seed + self.epoch * len(self) + index
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(erase_seed)
                image = self.erase(image)
        return image, label


class MaskedTest(Dataset):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def box(self, index, height, width):
        patch_h = max(1, round(height * MASK_FRACTION ** 0.5))
        patch_w = max(1, round(width * MASK_FRACTION ** 0.5))
        generator = torch.Generator().manual_seed(self.seed + index)
        top = int(torch.randint(height - patch_h + 1, (1,), generator=generator))
        left = int(torch.randint(width - patch_w + 1, (1,), generator=generator))
        return top, left, patch_h, patch_w

    def __getitem__(self, index):
        image, label = self.dataset[index]
        top, left, height, width = self.box(index, *image.shape[-2:])
        image = image.clone()
        image[:, top:top + height, left:left + width] = 0
        return image, label


def annotations(data, split):
    path = data / "oxford-iiit-pet" / "annotations" / f"{split}.txt"
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            image, label, *_ = line.split()
            records.append((f"{image}.jpg", int(label) - 1))
    return records


def first_per_class(indices, records, per_class):
    counts = [0] * CLASSES
    selected = []
    for index in indices:
        label = records[index][1]
        if counts[label] < per_class:
            selected.append(index)
            counts[label] += 1
    if any(count != per_class for count in counts):
        raise ValueError("Smoke subset needs every class")
    return selected


def prepare_data(args, config):
    train_transform = timm.data.create_transform(**config, is_training=True, re_prob=0.0)
    eval_transform = timm.data.create_transform(**config, is_training=False)
    trainval = OxfordIIITPet(args.data, split="trainval", transform=eval_transform, download=True)
    train_images = OxfordIIITPet(args.data, split="trainval", transform=train_transform)
    test_images = OxfordIIITPet(args.data, split="test", transform=eval_transform)
    train_records = annotations(args.data, "trainval")
    test_records = annotations(args.data, "test")
    classes = trainval.classes
    if (len(train_records) != len(trainval) or len(test_records) != len(test_images)
            or len(classes) != CLASSES or classes != test_images.classes):
        raise ValueError("Oxford-IIIT Pet annotations or class ordering differ between datasets")
    for image, label in train_records + test_records:
        breed = image.rsplit("_", 1)[0].lower().replace("_", " ")
        if not 0 <= label < CLASSES or classes[label].lower().replace("_", " ") != breed:
            raise ValueError(f"Oxford-IIIT Pet annotation and class map disagree for {image}")
    train_ids, val_ids = train_test_split(list(range(len(train_records))), test_size=0.2,
                                         stratify=[label for _, label in train_records],
                                         random_state=args.split_seed)
    test_ids = list(range(len(test_images)))
    filenames = [name for name, _ in train_records + test_records]
    if len(set(filenames)) != len(filenames) or set(train_ids) & set(val_ids):
        raise ValueError("An Oxford-IIIT Pet filename belongs to multiple splits")
    if args.smoke:
        train_ids = first_per_class(train_ids, train_records, 2)
        val_ids = first_per_class(val_ids, train_records, 1)
        test_ids = first_per_class(test_ids, test_records, 1)
    splits = (("train", train_ids, train_records), ("validation", val_ids, train_records),
              ("test", test_ids, test_records))
    rows = [(split, index, records[index][0], records[index][1], classes[records[index][1]])
            for split, indices, records in splits for index in indices]
    return (Subset(train_images, train_ids), Subset(trainval, val_ids), test_images, test_ids,
            test_records, classes, rows)


def loader(dataset, args, device, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(args.seed),
                      pin_memory=device.type == "cuda")


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    targets, predictions = [], []
    for images, labels in batches:
        predictions.extend(logits_for(model, images, device, CLASSES).argmax(1).cpu().tolist())
        targets.extend(labels.tolist())
    correct = sum(target == pred for target, pred in zip(targets, predictions, strict=True))
    return targets, predictions, correct


def train(model, train_data, val_loader, initial_state, variant, args, device):
    # timm's random resized crop uses Python's RNG; torchvision uses PyTorch's RNG.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model.load_state_dict(initial_state)
    view = TrainingView(train_data, variant == "random_erasing", args.seed)
    batches = loader(view, args, device, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    history, best_correct = [], -1
    checkpoint = args.output / f"{variant}.pt"
    print(f"Training {variant} on {device}, {len(view)} train images, {len(batches)} batches", flush=True)
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        view.epoch = epoch - 1
        loss_sum = 0.0
        for step, (images, labels) in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(logits_for(model, images, device, CLASSES), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(images)
            if step % 40 == 0:
                print(f"{variant} epoch {epoch} batch {step}/{len(batches)}", flush=True)
        targets, _, correct = evaluate(model, val_loader, device)
        mean_loss, accuracy = loss_sum / len(view), correct / len(targets)
        saved = correct > best_correct
        if saved:
            best_correct = correct
            torch.save(model.state_dict(), checkpoint)
        seconds = round(time.monotonic() - started, 2)
        history.append((variant, epoch, mean_loss, correct, len(targets), accuracy, int(saved), seconds))
        print(f"{variant} epoch={epoch} loss={mean_loss:.4f} val_accuracy={accuracy:.4f} ({seconds:.1f}s)", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description="Paired Random Erasing evaluation on Oxford-IIIT Pet")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Local copy of the pinned safetensors file")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--mask-seed", type=int)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--variant", choices=("both", *VARIANTS), help="Train or evaluate one variant (default: both)")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on a small class-balanced subset")
    parser.add_argument("--from-run", type=Path, help="Re-evaluate saved checkpoints with their recorded protocol")
    args = parser.parse_args()
    if args.from_run:
        previous = json.loads((args.from_run / "config.json").read_text(encoding="utf-8"))
        for name in ("epochs", "seed", "split_seed", "mask_seed", "lr", "batch_size", "smoke"):
            setattr(args, name, previous[name])
        if args.variant is None:
            args.variant = previous.get("variant", "both")
    args.variant = args.variant or "both"
    variants = VARIANTS if args.variant == "both" else (args.variant,)
    if args.split_seed is None:
        args.split_seed = args.seed
    if args.mask_seed is None:
        args.mask_seed = args.seed
    if args.smoke:
        args.epochs = 1
    if (min(args.epochs, args.batch_size, args.threads) < 1 or not 0 <= args.split_seed < 2**32
            or not 0 <= args.seed < 2**32 or not 0 <= args.mask_seed < 2**32 or not 0 < args.lr < float("inf")):
        parser.error("epochs, batch size, threads and LR must be positive; seeds must be unsigned 32-bit")

    device = device_for_run(args.threads)
    model, config = load_pretrained(args.weights)
    torch.manual_seed(args.seed)
    model.reset_classifier(CLASSES)
    model.to(device, memory_format=torch.channels_last)
    train_data, val, test, test_ids, records, classes, split_rows = prepare_data(args, config)
    if args.from_run and (classes != previous["classes"] or train_data.indices != previous["train_indices"]
                          or val.indices != previous["validation_indices"] or test_ids != previous["test_indices"]):
        raise ValueError("The current dataset and split do not match the saved run")
    benchmark_settings = protocol(len(test_ids), args.batch_size)
    benchmark_order = [(variant, condition)
                       for condition, order in zip(CONDITIONS, (variants, variants[::-1]), strict=True)
                       for variant in order]
    parameters, macs = model_cost(model, config["input_size"], device)
    metadata = run_metadata(device, config)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "split.csv", ("split", "index", "image", "class_id", "class_name"), split_rows)
    write_json(args.output / "config.json", {
        **metadata, "dataset": "Oxford-IIIT Pet", "classes": classes,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "split_seed": args.split_seed, "mask_seed": args.mask_seed, "lr": args.lr,
        "smoke": args.smoke, "variant": args.variant, "optimizer": "AdamW", "weight_decay": 0.01,
        "loss": "CrossEntropyLoss",
        "training_transform": str(train_data.dataset.transform),
        "selection": "highest clean validation Top-1; earliest epoch on ties",
        "erasing": ERASING, "test_mask_fraction": MASK_FRACTION,
        "train_indices": train_data.indices, "validation_indices": val.indices, "test_indices": test_ids,
        "inference_benchmark": {
            **benchmark_settings, "environment": metadata,
            "dtype": str(next(model.parameters()).dtype),
            "measurement_order": benchmark_order,
        },
    })
    print(f"Oxford-IIIT Pet train/val/test: {len(train_data)}/{len(val)}/{len(test_ids)}", flush=True)
    checkpoint_dir = args.from_run or args.output
    if args.from_run is None:
        initial_state = {name: param.detach().clone() for name, param in model.state_dict().items()}
        val_loader = loader(val, args, device)
        history = []
        for variant in variants:
            history.extend(train(model, train_data, val_loader, initial_state, variant, args, device))
            write_csv(args.output / "training.csv", ("variant", "epoch", "train_loss", "val_correct",
                      "val_samples", "val_accuracy", "saved_checkpoint", "seconds"), history)

    masked = MaskedTest(test, args.mask_seed)
    test_loaders = {name: loader(Subset(dataset, test_ids), args, device)
                    for name, dataset in zip(CONDITIONS, (test, masked), strict=True)}
    checkpoints = {variant: torch.load(checkpoint_dir / f"{variant}.pt", map_location="cpu", weights_only=True)
                   for variant in variants}
    timings = {}
    # Keep full test inference outside the benchmark phase and alternate model order.
    for variant, condition in benchmark_order:
        model.load_state_dict(checkpoints[variant])
        timings[variant, condition] = benchmark(model, test_loaders[condition].dataset, device, benchmark_settings)
    scores, rows = [], []
    for variant in variants:
        model.load_state_dict(checkpoints[variant])
        for condition, batches in test_loaders.items():
            truth, predictions, correct = evaluate(model, batches, device)
            accuracy = correct / len(truth)
            macro_f1 = f1_score(truth, predictions, labels=range(CLASSES), average="macro", zero_division=0)
            latency, throughput = timings[variant, condition]
            scores.append((variant, condition, len(truth), accuracy, macro_f1, correct,
                           round(latency, 6), parameters, macs, round(throughput, 6)))
            print(f"{variant} {condition}: {correct}/{len(truth)}, Top-1 {accuracy:.4%}, macro-F1 {macro_f1:.4%}, "
                  f"latency {latency:.2f} ms/image, params {parameters:,}, MACs/image {macs:,}, "
                  f"throughput {throughput:.2f} images/s", flush=True)
            for idx, label, predicted in zip(test_ids, truth, predictions, strict=True):
                name, expected_label = records[idx]
                if label != expected_label:
                    raise ValueError(f"Test label differs from annotation for {name}")
                rows.append((variant, condition, idx, classes[label], classes[predicted], name, label, predicted))
    write_csv(args.output / "metrics.csv", ("variant", "condition", "samples", "accuracy", "macro_f1", "correct",
              "latency_ms_per_image", "parameters", "macs_per_image", "throughput_images_per_sec"), scores)
    write_csv(args.output / "predictions.csv", ("variant", "condition", "test_index", "label", "prediction",
              "image", "class_id", "prediction_id"), rows)


if __name__ == "__main__":
    main()
