import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import timm
import torch
import torchvision
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


MODEL = "mobilenetv4_conv_small.e2400_r224_in1k"
WEIGHT_REPO = f"timm/{MODEL}"
WEIGHT_REVISION = "331fb803779522b685cf942e15f914fb6741c1eb"
WEIGHT_SHA256 = "7a7102ec18f62bbfb555b6fe829bbb5af749516b84174926c29ffdfdfc03aec4"


def load_pretrained(weights=None):
    if weights is None:
        weights = hf_hub_download(WEIGHT_REPO, "model.safetensors", revision=WEIGHT_REVISION)
    if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the pinned MobileNetV4 weights")
    model = timm.create_model(MODEL, pretrained=False)
    model.load_state_dict(load_file(weights))
    config = timm.data.resolve_model_data_config(model, use_test_size=False)
    if tuple(config["input_size"]) != (3, 224, 224):
        raise ValueError(f"Expected RGB 224x224, got {config['input_size']}")
    return model, config


def device_for_run(threads):
    if threads < 1:
        raise ValueError("CPU thread count must be positive")
    torch.set_num_threads(threads)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_metadata(device, config):
    return {
        "model": MODEL,
        "weights_repository": WEIGHT_REPO,
        "weights_revision": WEIGHT_REVISION,
        "weights_sha256": WEIGHT_SHA256,
        "preprocessing": config,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timm_version": timm.__version__,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "threads": torch.get_num_threads(),
        "platform": sys.platform,
    }


def logits_for(model, images, device, classes):
    logits = model(images.to(device, memory_format=torch.channels_last))
    if logits.shape != (len(images), classes):
        raise ValueError(f"Expected {(len(images), classes)} logits, got {tuple(logits.shape)}")
    return logits


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
