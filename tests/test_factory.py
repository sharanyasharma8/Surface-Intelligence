import json

import numpy as np
import torch
from PIL import Image

from surface_intelligence.data.factory import create_train_validation_subsets


def _write_coco_split(root, name):
    image_dir = root / name / "images"
    image_dir.mkdir(parents=True)
    image_path = image_dir / f"{name}.jpg"
    Image.new("RGB", (32, 32), (90, 110, 130)).save(image_path)
    annotation_file = root / name / "annotations.json"
    data = {
        "images": [{
            "id": 1, "file_name": image_path.name, "width": 32, "height": 32
        }],
        "categories": [
            {"id": 1, "name": "wall"},
            {"id": 2, "name": "floor"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1,
             "segmentation": [[1, 1, 30, 1, 30, 12, 1, 12]]},
            {"id": 2, "image_id": 1, "category_id": 2,
             "segmentation": [[1, 19, 30, 19, 30, 30, 1, 30]]},
        ],
    }
    annotation_file.write_text(json.dumps(data), encoding="utf-8")
    return image_dir, annotation_file


def test_ade_train_validation_split_is_deterministic(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    for index in range(10):
        name = f"room_{index:02d}"
        Image.new("RGB", (32, 32), (index, 90, 120)).save(image_dir / f"{name}.jpg")
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[2:14, :] = 1
        mask[18:30, :] = 4
        Image.fromarray(mask).save(mask_dir / f"{name}.png")

    config = {
        "data": {
            "format": "ade20k",
            "validation_fraction": 0.2,
            "train_images": str(image_dir),
            "train_annotations": str(mask_dir),
            "validation_fraction": 0.2,
        },
        "training": {"image_size": 32, "seed": 12},
    }
    train_a, valid_a = create_train_validation_subsets(config, "baseline")
    train_b, valid_b = create_train_validation_subsets(config, "baseline")

    assert len(train_a) == 8
    assert len(valid_a) == 2
    assert train_a.indices == train_b.indices
    assert valid_a.indices == valid_b.indices


def test_coco_uses_published_validation_split(tmp_path):
    train_images, train_annotations = _write_coco_split(tmp_path, "train")
    valid_images, valid_annotations = _write_coco_split(tmp_path, "valid")
    config = {
        "data": {
            "format": "coco",
            "train_images": str(train_images),
            "train_annotations": str(train_annotations),
            "valid_images": str(valid_images),
            "valid_annotations": str(valid_annotations),
        },
        "training": {"image_size": 32, "seed": 42},
    }

    train, valid = create_train_validation_subsets(config, "baseline")

    assert len(train) == 1
    assert len(valid) == 1
    assert train.image_dir == train_images
    assert valid.image_dir == valid_images
