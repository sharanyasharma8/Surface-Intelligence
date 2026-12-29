"""Validate dataset paths and print split statistics."""

import argparse
import json
from pathlib import Path

import yaml

from surface_intelligence.data.factory import create_dataset


def inspect_split(config: dict, split: str) -> dict:
    dataset = create_dataset(config, split)
    image, mask = dataset[0]
    source = config["data"].get("format", "coco")
    result = {
        "format": source,
        "images": len(dataset),
        "sample_tensor_shape": list(image.shape),
        "sample_mask_shape": list(mask.shape),
        "sample_mask_pixels": {
            "background": int((mask == 0).sum()),
            "wall": int((mask == 1).sum()),
            "floor": int((mask == 2).sum()),
        },
    }
    if source == "ade20k":
        result["sample_mask_pixels"]["ignored_void"] = int((mask == 255).sum())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    splits = ("train", "test") if config["data"].get("format") == "ade20k" else (
        "train", "valid", "test"
    )
    failures = []
    for split in splits:
        try:
            result = inspect_split(config, split)
            print(f"{split}: {json.dumps(result, indent=2)}")
        except Exception as error:
            print(f"{split}: ERROR: {error}")
            failures.append(split)

    if failures:
        raise SystemExit(f"Dataset inspection failed for: {', '.join(failures)}")
    print("Dataset inspection passed.")


if __name__ == "__main__":
    main()
