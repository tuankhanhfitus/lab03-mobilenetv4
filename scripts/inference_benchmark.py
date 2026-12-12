import math
import time

import torch
from torch import nn


MAX_SAMPLES = 128
WARMUP_STEPS = 5
REPEATS = 3
MAC_SCOPE = "Conv2d and Linear multiply-accumulates, excluding bias, normalization, activation and pooling"


def protocol(test_size, batch_size):
    if test_size < 1 or batch_size < 1:
        raise ValueError("Benchmark requires a nonempty test set and a positive batch size")
    latency_samples = min(test_size, MAX_SAMPLES)
    throughput_batch_size = min(latency_samples, batch_size)
    return {
        "latency_batch_size": 1,
        "latency_samples_per_repeat": latency_samples,
        "throughput_batch_size": throughput_batch_size,
        "throughput_samples_per_repeat": latency_samples // throughput_batch_size * throughput_batch_size,
        "warmup_forwards": WARMUP_STEPS,
        "repeats": REPEATS,
        "sample_selection": "evenly spaced indices in the evaluated test subset",
        "timing_scope": "model forward on preprocessed tensors resident on the device",
        "mac_scope": MAC_SCOPE,
    }


@torch.inference_mode()
def model_cost(model, input_size, device):
    model.eval()
    macs = 0

    def count_macs(layer, _inputs, output):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):
            inputs_per_output = (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
        else:
            inputs_per_output = layer.in_features
        macs += output.numel() * inputs_per_output

    sample = torch.zeros((1, *input_size), device=device, dtype=next(model.parameters()).dtype)
    sample = sample.contiguous(memory_format=torch.channels_last)
    hooks = [layer.register_forward_hook(count_macs) for layer in model.modules()
             if isinstance(layer, (nn.Conv2d, nn.Linear))]
    try:
        model(sample)
    finally:
        for hook in hooks:
            hook.remove()
    return sum(parameter.numel() for parameter in model.parameters()), macs


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_batches(model, batches, device, sync_each):
    for index in range(WARMUP_STEPS):
        model(batches[index % len(batches)])
    synchronize(device)
    started = time.perf_counter()
    for _ in range(REPEATS):
        for batch in batches:
            model(batch)
            if sync_each:
                synchronize(device)
    synchronize(device)
    return time.perf_counter() - started


@torch.inference_mode()
def benchmark(model, dataset, device, settings):
    model.eval()
    sample_count = settings["latency_samples_per_repeat"]
    images = torch.stack([dataset[index * len(dataset) // sample_count][0]
                          for index in range(sample_count)])
    images = images.to(device, memory_format=torch.channels_last)
    latency_seconds = time_batches(model, images.split(1), device, sync_each=True)
    throughput_count = settings["throughput_samples_per_repeat"]
    throughput_batches = images[:throughput_count].split(settings["throughput_batch_size"])
    throughput_seconds = time_batches(model, throughput_batches, device, sync_each=False)
    return (
        1000 * latency_seconds / (sample_count * REPEATS),
        throughput_count * REPEATS / throughput_seconds,
    )
