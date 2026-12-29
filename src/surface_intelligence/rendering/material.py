"""Projective texture mapping with mask-constrained lighting-aware blending."""

import cv2
import numpy as np

from surface_intelligence.geometry.surface import order_corners


def tile_texture(texture: np.ndarray, height: int, width: int, tile_size: int) -> np.ndarray:
    if tile_size < 8:
        raise ValueError("tile_size must be at least 8 pixels")
    texture = np.asarray(texture)
    if texture.ndim != 3 or texture.shape[2] != 3:
        raise ValueError("Texture must be an RGB image")
    tile = cv2.resize(texture, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    rows = int(np.ceil(height / tile_size))
    columns = int(np.ceil(width / tile_size))
    return np.tile(tile, (rows, columns, 1))[:height, :width].astype(np.uint8)


def render_material(
    image: np.ndarray,
    surface_mask: np.ndarray,
    texture: np.ndarray,
    corners: np.ndarray | list,
    tile_size: int = 128,
    opacity: float = 0.88,
    lighting_strength: float = 0.35,
    texture_rotation: float = 0.0,
) -> np.ndarray:
    """Project a repeated texture into a surface quadrilateral.

    Inputs and output are RGB uint8 arrays. Pixels outside the supplied surface
    mask are left unchanged. A single homography models one planar surface.
    """
    image = np.asarray(image)
    mask = np.asarray(surface_mask)
    texture = np.asarray(texture)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be an RGB array")
    height, width = image.shape[:2]
    if mask.shape != (height, width):
        raise ValueError("Surface mask dimensions must match the image")
    if texture.ndim != 3 or texture.shape[2] != 3:
        raise ValueError("Texture must be an RGB array")
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    if not 0 <= lighting_strength <= 1:
        raise ValueError("lighting_strength must be between 0 and 1")
    if not np.isfinite(texture_rotation):
        raise ValueError("texture_rotation must be finite")

    destination = order_corners(corners)
    source = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    repeated = tile_texture(texture, height, width, tile_size)

    if texture_rotation % 360:
        rotation = cv2.getRotationMatrix2D(
            (width / 2.0, height / 2.0), float(texture_rotation), 1.0
        )
        repeated = cv2.warpAffine(
            repeated,
            rotation,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )

    warped = cv2.warpPerspective(
        repeated,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    polygon = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(polygon, np.round(destination).astype(np.int32), 1)
    active = (mask > 0) & (polygon > 0)
    if not np.any(active):
        raise ValueError("The surface mask does not overlap the selected quadrilateral")

    source_float = image.astype(np.float32)
    material_float = warped.astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    illumination = cv2.GaussianBlur(
        gray, (0, 0), sigmaX=max(3.0, min(height, width) / 30.0)
    )
    shading = np.clip(gray / np.maximum(illumination, 0.08), 0.65, 1.35)
    material_float *= (1.0 + lighting_strength * (shading - 1.0))[:, :, None]

    result = source_float.copy()
    result[active] = (
        opacity * material_float[active] + (1.0 - opacity) * source_float[active]
    )
    return np.clip(result, 0, 255).astype(np.uint8)
