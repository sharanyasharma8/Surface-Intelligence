import numpy as np
from PIL import Image

from surface_intelligence.data.ade20k_dataset import ADE20KSurfaceDataset


def test_ade20k_class_mapping_and_pairing(tmp_path):
    image_dir = tmp_path / "images"
    annotation_dir = tmp_path / "annotations"
    image_dir.mkdir()
    annotation_dir.mkdir()

    Image.new("RGB", (40, 40), (90, 110, 130)).save(image_dir / "room.jpg")
    source_mask = np.zeros((40, 40), dtype=np.uint8)
    source_mask[2:18, 2:38] = 1
    source_mask[22:38, 2:38] = 4
    source_mask[18:22, :] = 7
    Image.fromarray(source_mask).save(annotation_dir / "room.png")

    dataset = ADE20KSurfaceDataset(image_dir, annotation_dir, image_size=32)
    image, mask = dataset[0]

    assert tuple(image.shape) == (3, 32, 32)
    assert tuple(mask.shape) == (32, 32)
    assert set(np.unique(mask.numpy()).tolist()) == {0, 1, 2, 255}
    assert int((mask == 1).sum()) > 0
    assert int((mask == 2).sum()) > 0
    assert int((mask == 255).sum()) > 0
    assert dataset.images[0]["file_name"] == "room.jpg"
