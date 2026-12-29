import numpy as np
import torch
from PIL import Image

from surface_intelligence.data.factory import create_train_validation_subsets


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
