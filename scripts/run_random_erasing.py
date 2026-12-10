import argparse
import csv
import json
from pathlib import Path

import torch
import timm
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import RandomErasing


class MaskedTest(Dataset):
    def __init__(self, dataset, fraction, seed):
        self.dataset = dataset
        self.fraction = fraction
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        image = image.clone()
        height, width = image.shape[-2:]
        patch_h = max(1, round(height * self.fraction ** 0.5))
        patch_w = max(1, round(width * self.fraction ** 0.5))
        generator = torch.Generator().manual_seed(self.seed + index)
        top = int(torch.randint(height - patch_h + 1, (1,), generator=generator))
        left = int(torch.randint(width - patch_w + 1, (1,), generator=generator))
        image[:, top:top + patch_h, left:left + patch_w] = 0
        return image, label


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    targets, predictions = [], []
    for images, labels in loader:
        predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
        targets.extend(labels.tolist())
    accuracy = sum(a == b for a, b in zip(targets, predictions)) / len(targets)
    macro_f1 = f1_score(targets, predictions, labels=list(range(37)),
                        average="macro", zero_division=0)
    return accuracy, macro_f1, targets, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.seed < 0:
        parser.error("epochs/batch-size/lr must be positive and seed nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "mobilenetv4_conv_small.e2400_r224_in1k"
    torch.manual_seed(args.seed)
    base = timm.create_model(model_name, pretrained=True, num_classes=37)
    config = timm.data.resolve_model_data_config(base)
    initial_state = base.state_dict()
    train_transform = timm.data.create_transform(
        **config, is_training=True, re_prob=0.0)
    eval_transform = timm.data.create_transform(**config, is_training=False)

    def dataset(split, transform):
        return OxfordIIITPet(args.data, split=split, transform=transform, download=True)

    trainval = dataset("trainval", eval_transform)
    labels = [int(line.split()[1]) - 1 for line in
              (args.data / "oxford-iiit-pet" / "annotations" / "trainval.txt")
              .read_text().splitlines() if line.strip() and not line.startswith("#")]
    if len(labels) != len(trainval):
        raise ValueError("Annotation count differs from the dataset length")
    train_ids, val_ids = train_test_split(
        list(range(len(trainval))), test_size=0.2, stratify=labels, random_state=args.seed)
    test = dataset("test", eval_transform)
    erase = RandomErasing(p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0)

    def augmented(image):
        return erase(train_transform(image))

    (args.output / "config.json").write_text(json.dumps({
        **vars(args), "model": model_name, "device": str(device),
        "torch_version": torch.__version__, "timm_version": timm.__version__,
        "data_config": config, "train_indices": train_ids, "validation_indices": val_ids,
        "erase_probability": 0.25, "erase_scale": [0.02, 0.20],
        "test_mask_fraction": 0.25,
    }, default=str, indent=2))

    def loader(data, shuffle=False):
        return DataLoader(data, batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed))

    val_loader = loader(Subset(trainval, val_ids))
    tests = {"clean": loader(test), "masked": loader(MaskedTest(test, 0.25, args.seed))}
    scores, rows = [], []
    for variant, transform in (("baseline", train_transform), ("random_erasing", augmented)):
        torch.manual_seed(args.seed)
        model = timm.create_model(model_name, pretrained=False, num_classes=37)
        model.load_state_dict(initial_state)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        loss_fn = nn.CrossEntropyLoss()
        train_loader = loader(Subset(dataset("trainval", transform), train_ids), shuffle=True)
        best_accuracy = -1.0
        checkpoint = args.output / f"{variant}.pt"
        for epoch in range(args.epochs):
            model.train()
            for images, targets in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(images.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()
            accuracy, _, _, _ = evaluate(model, val_loader, device)
            print(f"{variant} epoch={epoch + 1} val_accuracy={accuracy:.4f}", flush=True)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        for condition, test_loader in tests.items():
            accuracy, macro_f1, truth, predictions = evaluate(model, test_loader, device)
            scores.append((variant, condition, len(truth), accuracy, macro_f1))
            rows.extend((variant, condition, index, test.classes[label], test.classes[pred])
                        for index, (label, pred) in enumerate(zip(truth, predictions)))
    for name, header, records in (
        ("metrics.csv", ("variant", "condition", "samples", "accuracy", "macro_f1"), scores),
        ("predictions.csv", ("variant", "condition", "test_index", "label", "prediction"), rows),
    ):
        with (args.output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)


if __name__ == "__main__":
    main()
