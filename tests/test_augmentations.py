import random

import numpy as np
from PIL import Image

from surface_intelligence.data.augmentations import augment_pair


def test_baseline_augmentation_keeps_image_and_mask_dimensions():
    image = Image.new("RGB", (48, 48), (100, 120, 140))
    mask = Image.fromarray(np.zeros((48, 48), dtype=np.uint8))

    result_image, result_mask = augment_pair(image, mask, "baseline")

    assert result_image.size == image.size
    assert result_mask.size == mask.size


def test_robust_augmentation_accepts_void_border_value():
    image = Image.new("RGB", (64, 64), (100, 120, 140))
    mask_values = np.zeros((64, 64), dtype=np.uint8)
    mask_values[0, :] = 255
    mask = Image.fromarray(mask_values)

    random.seed(3)
    result_image, result_mask = augment_pair(
        image, mask, "robust", mask_fill_value=255
    )

    assert result_image.size == image.size
    assert result_mask.size == mask.size
    assert set(np.unique(np.asarray(result_mask))).issubset({0, 255})
