"""Helpers for controlled segmentation-to-material comparison."""

import cv2
import numpy as np

from surface_intelligence.geometry.surface import order_corners


def corners_from_mask(mask: np.ndarray) -> np.ndarray:
    """Fit a minimum-area quadrilateral to a non-empty ground-truth surface mask."""
    values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError("Surface mask must be two-dimensional")
    points = cv2.findNonZero((values > 0).astype(np.uint8))
    if points is None:
        raise ValueError("Surface mask is empty")
    rectangle = cv2.minAreaRect(points)
    return order_corners(cv2.boxPoints(rectangle))


def binary_overlap_metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    """Calculate binary IoU and Dice for masks that already exclude ignored pixels."""
    target = np.asarray(target, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction masks must have the same shape")

    intersection = int(np.logical_and(target, prediction).sum())
    target_area = int(target.sum())
    prediction_area = int(prediction.sum())
    union = target_area + prediction_area - intersection
    denominator = target_area + prediction_area
    return {
        "iou": intersection / union if union else 0.0,
        "dice": 2 * intersection / denominator if denominator else 0.0,
        "target_pixels": target_area,
        "prediction_pixels": prediction_area,
        "intersection_pixels": intersection,
    }


def create_procedural_tile_texture(size: int = 256, grout: int = 4) -> np.ndarray:
    """Create a simple synthetic ceramic-tile pattern for pipeline testing."""
    if size < 64 or grout < 1 or grout >= size // 4:
        raise ValueError("Texture size or grout width is out of range")

    texture = np.full((size, size, 3), 222, dtype=np.uint8)
    tile_count = 4
    cell = size // tile_count
    shades = (218, 231, 224, 226, 215, 229, 221, 233, 219, 227, 216, 230, 224, 218, 232, 220)
    index = 0
    for row in range(tile_count):
        for column in range(tile_count):
            left = column * cell + grout
            top = row * cell + grout
            right = min(size, (column + 1) * cell)
            bottom = min(size, (row + 1) * cell)
            shade = shades[index]
            texture[top:bottom, left:right] = (shade, shade, min(255, shade + 2))
            index += 1

    texture[::cell, :] = (165, 165, 165)
    texture[:, ::cell] = (165, 165, 165)
    return texture
