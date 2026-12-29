"""Evaluate a saved checkpoint on a requested split."""

import argparse
import json
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from surface_intelligence.data.coco_dataset import CocoSurfaceDataset
from surface_intelligence.evaluation.engine import evaluate_model
from surface_intelligence.inference.predictor import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    model, checkpoint_config, device = load_checkpoint(args.checkpoint)
    split_name = "valid" if args.split == "valid" else "test"
    dataset = CocoSurfaceDataset(
        config["data"][f"{split_name}_images"],
        config["data"][f"{split_name}_annotations"],
        config["training"]["image_size"],
    )
    loader = DataLoader(
        dataset, batch_size=config["training"]["batch_size"], shuffle=False,
        num_workers=config["training"]["workers"]
    )
    metrics = evaluate_model(model, loader, device, checkpoint_config["classes"]["count"])
    output = args.output or str(Path(args.checkpoint).parent / f"{args.split}-metrics.json")
    with Path(output).open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
