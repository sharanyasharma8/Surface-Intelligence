import numpy as np
import pytest

from surface_intelligence.evaluation.material_comparison import (
    binary_overlap_metrics,
    corners_from_mask,
    create_procedural_tile_texture,
)


def test_binary_overlap_metrics():
    target = np.array([[1, 1, 0], [0, 1, 0]], dtype=bool)
    prediction = np.array([[1, 0, 0], [0, 1, 1]], dtype=bool)

    result = binary_overlap_metrics(target, prediction)

    assert result["iou"] == 0.5
    assert result["dice"] == 2 / 3


def test_corners_from_surface_mask():
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[10:50, 20:70] = 1

    corners = corners_from_mask(mask)

    assert corners.shape == (4, 2)
    assert np.isfinite(corners).all()


def test_corners_from_empty_mask_fails():
    with pytest.raises(ValueError, match="empty"):
        corners_from_mask(np.zeros((20, 20), dtype=np.uint8))


def test_procedural_tile_texture_is_rgb():
    texture = create_procedural_tile_texture()

    assert texture.shape == (256, 256, 3)
    assert texture.dtype == np.uint8
    assert len(np.unique(texture.reshape(-1, 3), axis=0)) > 4
