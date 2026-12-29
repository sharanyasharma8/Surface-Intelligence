"""Evaluate a saved checkpoint and write per-image failure reports."""

import argparse
import json
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from surface_intelligence.data.coco_dataset import CocoSurfaceDataset
from surface_intelligence.evaluation.failure_analysis import (
    evaluate_with_per_image,
    read_condition_tags,
    save_failure_cases,
    summarize_conditions,
    write_per_image_csv,
)
from surface_intelligence.inference.predictor import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--output", default=None)
    parser.add_argument("--tags", default="data/condition_tags.csv")
    parser.add_argument("--failure-limit", type=int, default=20)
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
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["workers"],
    )

    metrics, records = evaluate_with_per_image(
        model, loader, device, checkpoint_config["classes"]["count"]
    )
    output_dir = Path(args.output or Path(args.checkpoint).parent / args.split)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_per_image_csv(records, output_dir / "per-image-metrics.csv")
    failures = save_failure_cases(
        model, dataset, records, device, output_dir / "failure_cases",
        limit=max(0, args.failure_limit),
    )

    tags_path = Path(args.tags)
    if tags_path.is_file():
        grouped = summarize_conditions(records, read_condition_tags(tags_path))
        with (output_dir / "condition-summary.json").open("w", encoding="utf-8") as handle:
            json.dump(grouped, handle, indent=2)
    else:
        print(
            f"No condition tags found at {tags_path}. Add a CSV with filename,conditions "
            "to group per-image metrics by room condition."
        )

    print(json.dumps(metrics, indent=2))
    print(f"Saved {len(records)} per-image rows and {len(failures)} failure panels to {output_dir}")


if __name__ == "__main__":
    main()
