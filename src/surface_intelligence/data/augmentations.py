"""Paired image and semantic-mask augmentation policies."""

import random

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


AUGMENTATION_POLICIES = ("baseline", "photometric", "robust")


def augment_pair(
    image: Image.Image,
    mask: Image.Image,
    policy: str,
    mask_fill_value: int = 0,
) -> tuple[Image.Image, Image.Image]:
    """Apply paired image/mask transforms while preserving the mask's void value."""
    if policy not in AUGMENTATION_POLICIES:
        raise ValueError(f"Unknown augmentation policy: {policy}")
    if not 0 <= mask_fill_value <= 255:
        raise ValueError("mask_fill_value must fit in an 8-bit mask")

    image = image.copy()
    mask = mask.copy()

    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if policy in ("photometric", "robust"):
        if random.random() < 0.8:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.8:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.6:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.7, 1.3))
        if random.random() < 0.35:
            gamma = random.uniform(0.75, 1.3)
            values = np.asarray(image).astype(np.float32) / 255.0
            image = Image.fromarray(np.clip(values ** gamma * 255.0, 0, 255).astype(np.uint8))

    if policy == "robust":
        if random.random() < 0.5:
            width, height = image.size
            margin_x = width * random.uniform(0.0, 0.035)
            margin_y = height * random.uniform(0.0, 0.035)
            source = np.float32(
                [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
            )
            target = np.float32(
                [
                    [random.uniform(0, margin_x), random.uniform(0, margin_y)],
                    [width - 1 - random.uniform(0, margin_x), random.uniform(0, margin_y)],
                    [width - 1 - random.uniform(0, margin_x), height - 1 - random.uniform(0, margin_y)],
                    [random.uniform(0, margin_x), height - 1 - random.uniform(0, margin_y)],
                ]
            )
            transform = cv2.getPerspectiveTransform(source, target)
            image_array = cv2.warpPerspective(
                np.asarray(image), transform, (width, height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            mask_array = cv2.warpPerspective(
                np.asarray(mask), transform, (width, height),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                borderValue=int(mask_fill_value)
            )
            image = Image.fromarray(image_array)
            mask = Image.fromarray(mask_array.astype(np.uint8))

        if random.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.2)))
        if random.random() < 0.25:
            values = np.asarray(image).astype(np.float32)
            noise = np.random.normal(0.0, random.uniform(2.0, 8.0), values.shape)
            image = Image.fromarray(np.clip(values + noise, 0, 255).astype(np.uint8))

    return image, mask
