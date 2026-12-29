import numpy as np

from surface_intelligence.rendering.material import render_material


def test_render_changes_only_selected_surface():
    image = np.full((64, 64, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[12:52, 12:52] = 1
    texture = np.zeros((16, 16, 3), dtype=np.uint8)
    texture[:, :] = [180, 80, 40]
    corners = [[12, 12], [51, 12], [51, 51], [12, 51]]

    result = render_material(image, mask, texture, corners, tile_size=16)

    assert result.shape == image.shape
    assert np.array_equal(result[0, 0], image[0, 0])
    assert not np.array_equal(result[30, 30], image[30, 30])


def test_render_preserves_occluded_object_pixels():
    image = np.full((64, 64, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:56, 8:56] = 1
    mask[26:38, 26:38] = 0
    texture = np.full((16, 16, 3), 220, dtype=np.uint8)
    corners = [[8, 8], [55, 8], [55, 55], [8, 55]]

    result = render_material(image, mask, texture, corners, tile_size=16)

    assert np.array_equal(result[30, 30], image[30, 30])
    assert not np.array_equal(result[18, 18], image[18, 18])
