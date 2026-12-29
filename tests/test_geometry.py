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


def test_order_corners_handles_skewed_quadrilateral():
    points = [[30, 5], [80, 25], [65, 90], [5, 55]]
    ordered = order_corners(points)
    assert ordered.shape == (4, 2)
    assert len(np.unique(ordered, axis=0)) == 4


def test_order_corners_rejects_non_finite_points():
    with pytest.raises(ValueError, match="finite"):
        order_corners([[0, 0], [1, 0], [1, np.nan], [0, 1]])
