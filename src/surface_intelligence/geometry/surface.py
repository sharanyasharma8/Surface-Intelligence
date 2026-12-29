"""Surface quadrilateral validation and estimation."""

import cv2
import numpy as np


def order_corners(points: np.ndarray | list) -> np.ndarray:
    """Order four convex points clockwise from the upper-left point."""
    points = np.asarray(points, dtype=np.float32)
    if points.size != 8 or not np.isfinite(points).all():
        raise ValueError("Exactly four finite corner points are required")
    points = points.reshape(4, 2)
    if len(np.unique(points, axis=0)) != 4:
        raise ValueError("The four corner points must be distinct")

    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0).astype(np.float32)

    contour = ordered.reshape(-1, 1, 2).astype(np.int32)
    if not cv2.isContourConvex(contour):
        raise ValueError("Corner points must form a convex quadrilateral")
    if abs(float(cv2.contourArea(contour))) < 1.0:
        raise ValueError("Corner points must enclose a non-zero area")
    return ordered


def estimate_quadrilateral(mask: np.ndarray, min_area_ratio: float = 0.05) -> dict:
    """Estimate a surface quadrilateral from the largest mask contour.

    The confidence field is a geometric heuristic, not a calibrated probability.
    Raises when a stable four-corner contour cannot be found.
    """
    values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError("Surface mask must be a two-dimensional array")
    if not 0.0 <= min_area_ratio <= 1.0:
        raise ValueError("min_area_ratio must be between 0 and 1")
    binary = (values > 0).astype(np.uint8)
    height, width = binary.shape
    image_area = float(height * width)
    if image_area == 0 or binary.max() == 0:
        raise ValueError("Surface mask is empty")

    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No surface contour found")

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    area_ratio = area / image_area
    if area_ratio < min_area_ratio:
        raise ValueError(
            f"Detected surface is too small ({area_ratio:.3f} of image); "
            "use manually selected corners."
        )

    perimeter = cv2.arcLength(contour, True)
    candidate = None
    fit_ratio = 0.0
    for fraction in np.linspace(0.005, 0.12, 40):
        approximation = cv2.approxPolyDP(contour, fraction * perimeter, True)
        if len(approximation) == 4:
            candidate = approximation.reshape(4, 2).astype(np.float32)
            fit_ratio = min(
                1.0,
                abs(float(cv2.contourArea(approximation))) / max(area, 1.0),
            )
            break

    if candidate is None:
        raise ValueError(
            "Could not estimate a four-corner surface from this mask. "
            "Use assisted mode and provide four corners."
        )

    return {
        "corners": order_corners(candidate),
        "area_ratio": area_ratio,
        "contour_fit": fit_ratio,
        "confidence_heuristic": float(
            np.clip(fit_ratio * min(1.0, area_ratio / 0.2), 0, 1)
        ),
        "note": "Heuristic geometry score; inspect the corners before rendering.",
    }
