"""Validate the downloaded COCO dataset and print split statistics."""

import argparse
import json
from pathlib import Path

import yaml

from surface_intelligence.data.coco_dataset import CocoSurfaceDataset


def inspect_split(image_dir: str, annotation_file: str, image_size: int) -> dict:
    image_dir = Path(image_dir)
    annotation_file = Path(annotation_file)
    with annotation_file.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    category_names = {int(item["id"]): item["name"].strip().lower()
                      for item in data.get("categories", [])}
    image_ids = {int(item["id"]) for item in data.get("images", [])}
    missing_images = [
        item["file_name"] for item in data.get("images", [])
        if not (image_dir / item["file_name"]).is_file()
    ]
    dataset = CocoSurfaceDataset(image_dir, annotation_file, image_size=image_size)
    sample_image, sample_mask = dataset[0]
    class_pixels = {
        "background": int((sample_mask == 0).sum()),
        "wall": int((sample_mask == 1).sum()),
        "floor": int((sample_mask == 2).sum()),
    }
    invalid_annotations = sum(
        int(item["image_id"]) not in image_ids for item in data.get("annotations", [])
    )
    return {
        "images": len(data.get("images", [])),
        "annotations": len(data.get("annotations", [])),
        "categories": category_names,
        "missing_images": len(missing_images),
        "orphan_annotations": invalid_annotations,
        "sample_tensor_shape": list(sample_image.shape),
        "sample_mask_pixels": class_pixels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    failures = []
    for split in ("train", "valid", "test"):
        image_dir = config["data"][f"{split}_images"]
        annotation_file = config["data"][f"{split}_annotations"]
        try:
            result = inspect_split(
                image_dir, annotation_file, int(config["training"]["image_size"])
            )
            print(f"{split}: {json.dumps(result, indent=2)}")
            if result["missing_images"] or result["orphan_annotations"]:
                failures.append(split)
        except Exception as error:
            print(f"{split}: ERROR: {error}")
            failures.append(split)

    if failures:
        raise SystemExit(f"Dataset inspection failed for: {', '.join(failures)}")
    print("Dataset inspection passed.")


if __name__ == "__main__":
    main()
