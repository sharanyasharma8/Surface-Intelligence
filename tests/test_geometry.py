import numpy as np
import pytest

from surface_intelligence.geometry.surface import estimate_quadrilateral, order_corners


def test_estimate_rectangle_from_mask():
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[30:90, 20:110] = 1
    result = estimate_quadrilateral(mask)
    assert result["corners"].shape == (4, 2)
    assert result["area_ratio"] > 0.3


def test_empty_mask_fails():
    with pytest.raises(ValueError, match="empty"):
        estimate_quadrilateral(np.zeros((20, 20), dtype=np.uint8))


def test_corner_ordering_rejects_duplicate_points():
    with pytest.raises(ValueError):
        order_corners([[0, 0], [1, 0], [1, 0], [0, 1]])
