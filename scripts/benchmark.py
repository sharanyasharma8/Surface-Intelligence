"""Measure single-image model forward-pass latency and memory."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from surface_intelligence.evaluation.benchmarking import benchmark_forward_pass
from surface_intelligence.inference.predictor import (
    load_checkpoint,
    prepare_image_tensor,
)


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
    tensor = prepare_image_tensor(image, image_size)
    result = benchmark_forward_pass(
        model, tensor, device, warmup=args.warmup, iterations=args.iterations
    )
    result["image_size"] = image_size
    result["input_image"] = Path(args.image).name
    result["image_preprocessing_scope"] = (
        "image decode, resize and normalization excluded from the model forward timing"
    )

    output = args.output or str(Path(args.checkpoint).parent / "benchmark.json")
    with Path(output).open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
