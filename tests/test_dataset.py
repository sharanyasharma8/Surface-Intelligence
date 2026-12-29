import json

import numpy as np
import pytest
from PIL import Image

from surface_intelligence.data.coco_dataset import CocoSurfaceDataset


def _write_coco(image_dir, annotation_file, image_name="room.png", image_size=(32, 32)):
    Image.new("RGB", image_size, (120, 130, 140)).save(image_dir / image_name)
    data = {
        "images": [{"id": 1, "file_name": image_name, "width": 32, "height": 32}],
        "categories": [
            {"id": 1, "name": "wall"},
            {"id": 2, "name": "background"},
            {"id": 3, "name": "floor"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1,
             "segmentation": [[1, 1, 30, 1, 30, 12, 1, 12]]},
            {"id": 2, "image_id": 1, "category_id": 3,
             "segmentation": [[1, 19, 30, 19, 30, 30, 1, 30]]},
        ],
    }
    annotation_file.write_text(json.dumps(data), encoding="utf-8")


def test_coco_polygon_dataset(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    annotation_file = tmp_path / "annotations.json"
    _write_coco(image_dir, annotation_file)

    dataset = CocoSurfaceDataset(image_dir, annotation_file, image_size=32)
    image, mask = dataset[0]

    assert tuple(image.shape) == (3, 32, 32)
    assert tuple(mask.shape) == (32, 32)
    assert set(np.unique(mask.numpy()).tolist()) == {0, 1, 2}


def test_coco_dataset_fails_fast_when_image_is_missing(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    annotation_file = tmp_path / "annotations.json"
    data = {
        "images": [{"id": 1, "file_name": "missing.png", "width": 32, "height": 32}],
        "categories": [{"id": 1, "name": "wall"}, {"id": 2, "name": "floor"}],
        "annotations": [],
    }
    annotation_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="COCO images are missing"):
        CocoSurfaceDataset(image_dir, annotation_file, image_size=32)
