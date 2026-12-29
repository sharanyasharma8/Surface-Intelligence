import json

import numpy as np
from PIL import Image

from surface_intelligence.data.coco_dataset import CocoSurfaceDataset


def test_coco_polygon_dataset(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (32, 32), (120, 130, 140)).save(image_dir / "room.png")
    data = {
        "images": [{"id": 1, "file_name": "room.png", "width": 32, "height": 32}],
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
    annotation_file = tmp_path / "annotations.json"
    annotation_file.write_text(json.dumps(data), encoding="utf-8")

    dataset = CocoSurfaceDataset(image_dir, annotation_file, image_size=32)
    image, mask = dataset[0]

    assert tuple(image.shape) == (3, 32, 32)
    assert tuple(mask.shape) == (32, 32)
    assert set(np.unique(mask.numpy()).tolist()) == {0, 1, 2}
