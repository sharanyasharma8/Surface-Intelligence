"""Repeatable forward-pass benchmarks for model comparison."""

import os
import platform
import time

import numpy as np
import torch


def _cpu_name() -> str:
    processor = platform.processor().strip()
    if processor and processor.lower() not in ("x86_64", "amd64", "aarch64"):
        return processor
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return processor or platform.machine()


@torch.no_grad()
def benchmark_forward_pass(
    model: torch.nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    iterations: int = 50,
) -> dict:
    """Measure batch-one model latency with device synchronization."""
    if sample.ndim != 4 or sample.shape[0] < 1:
        raise ValueError("sample must be a non-empty NCHW tensor")
    if iterations < 1 or warmup < 0:
        raise ValueError("iterations must be positive and warmup cannot be negative")

    model.eval()
    inputs = sample[:1].to(device)
    for _ in range(warmup):
        model(inputs)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    timings = []
    for _ in range(iterations):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter() - started) * 1000.0)

    mean_ms = float(np.mean(timings))
    return {
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else _cpu_name()
        ),
        "cpu_logical_cores": os.cpu_count(),
        "torch_cpu_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "input_shape": list(inputs.shape),
        "batch_size": 1,
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "latency_ms_mean": mean_ms,
        "latency_ms_median": float(np.median(timings)),
        "latency_ms_p90": float(np.percentile(timings, 90)),
        "throughput_images_per_second": float(1000.0 / mean_ms),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda" else None
        ),
        "timing_scope": "model forward pass only; preprocessing and postprocessing excluded",
    }
