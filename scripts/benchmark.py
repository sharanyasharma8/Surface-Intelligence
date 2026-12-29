"""Measure single-image model forward-pass latency and memory."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from surface_intelligence.inference.predictor import load_checkpoint, predict_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    model, config, device = load_checkpoint(args.checkpoint)
    image = Image.open(args.image).convert("RGB")
    image_size = int(config["training"]["image_size"])

    for _ in range(max(0, args.warmup)):
        predict_image(model, image, device, image_size)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    timings = []
    for _ in range(max(1, args.iterations)):
        _, elapsed = predict_image(model, image, device, image_size)
        timings.append(elapsed)

    mean_ms = sum(timings) / len(timings)
    result = {
        "model": model.__class__.__name__,
        "device": str(device),
        "image_size": image_size,
        "warmup_iterations": args.warmup,
        "measured_iterations": len(timings),
        "latency_ms_mean": mean_ms,
        "latency_ms_median": sorted(timings)[len(timings) // 2],
        "throughput_images_per_second": 1000.0 / mean_ms,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda" else None
        ),
        "timing_scope": "model forward pass only; preprocessing and resizing excluded",
    }
    output = args.output or str(Path(args.checkpoint).parent / "benchmark.json")
    with Path(output).open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
