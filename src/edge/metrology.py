"""Sub-pixel dimensional measurement of a part in one image.

Steps:

1. Gaussian blur and Canny edges on the grey image.
2. A small morphological close connects the two sides of each boundary.
3. The largest closed contour is taken as the part outline.
4. A minimum-area bounding box (``cv2.minAreaRect``) is fitted to the
   contour; its four corners are refined to sub-pixel accuracy with
   ``cv2.cornerSubPix``.
5. Width, height and area are computed from the refined box corners and
   divided by the pixel-to-millimetre scale.
6. A feature fails when it is outside ``target_mm +/- tolerance_mm``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

import cv2
import numpy as np

CANNY_LOW = 50
CANNY_HIGH = 150
SUBPIX_WINDOW = (5, 5)
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)


class MeasurementError(RuntimeError):
    """Raised when no usable part outline is found."""


@dataclass(frozen=True)
class PartMeasurements:
    """Measured geometry of one part, in pixels and millimetres."""

    width_px: float
    height_px: float
    width_mm: float
    height_mm: float
    area_px2: float
    area_mm2: float
    angle_deg: float  # long axis in (-90, 90]; positive is clockwise on screen
    corners_px: np.ndarray  # (4, 2) refined corners, clockwise

    def values_mm(self) -> Dict[str, float]:
        """Named features used by the tolerance check."""
        return {"width": self.width_mm, "height": self.height_mm, "area": self.area_mm2}


@dataclass(frozen=True)
class FeatureResult:
    """Result of one tolerance check."""

    name: str
    target_mm: float
    tolerance_mm: float
    measured_mm: float
    error_mm: float  # measured_mm - target_mm
    passed: bool  # abs(error_mm) <= tolerance_mm


@dataclass(frozen=True)
class ToleranceReport:
    """Result of all tolerance checks for one part."""

    results: List[FeatureResult]

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.results)

    @property
    def failures(self) -> List[FeatureResult]:
        return [result for result in self.results if not result.passed]


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel grey image."""
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def part_edges(gray: np.ndarray) -> np.ndarray:
    """Binary Canny edge map of the part boundaries."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH, apertureSize=3, L2gradient=True)


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order the corners of a convex polygon clockwise around their centroid."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return pts[np.argsort(angles)]


def refine_corners(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Move contour corners to sub-pixel positions with cornerSubPix."""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(gray, pts, SUBPIX_WINDOW, (-1, -1), SUBPIX_CRITERIA)
    return pts.reshape(-1, 2).astype(np.float64)


def find_part_outline(gray: np.ndarray, min_area_px: float = 200.0) -> np.ndarray:
    """Find the part outline and return its (usually 4) refined corners (px)."""
    edges = part_edges(gray)
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    if not contours:
        raise MeasurementError("no part outline found above the minimum area")

    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return refine_corners(gray, np.asarray(box, dtype=np.float64))


def part_bbox(
    corners_px: np.ndarray,
    image_shape: Tuple[int, ...],
    margin: float = 0.0,
) -> Tuple[int, int, int, int]:
    """Axis-aligned bounding box (x, y, w, h) around the refined corners.

    ``margin`` is a fraction of the box size added on each side (0.05 = 5%).
    The box is clipped to the image size.
    """
    pts = np.asarray(corners_px, dtype=np.float64).reshape(-1, 2)
    height, width = int(image_shape[0]), int(image_shape[1])
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    pad_x = (x_max - x_min) * float(margin)
    pad_y = (y_max - y_min) * float(margin)
    x0 = int(max(0, np.floor(x_min - pad_x)))
    y0 = int(max(0, np.floor(y_min - pad_y)))
    x1 = int(min(width, np.ceil(x_max + pad_x)))
    y1 = int(min(height, np.ceil(y_max + pad_y)))
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def crop_part(
    image: np.ndarray,
    corners_px: np.ndarray,
    margin: float = 0.0,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop the inspected part from the image. Returns (crop, (x, y, w, h))."""
    x, y, w, h = part_bbox(corners_px, image.shape[:2], margin)
    if w <= 0 or h <= 0:
        raise MeasurementError("empty part bounding box")
    return image[y : y + h, x : x + w], (x, y, w, h)


def measure_part(
    image: np.ndarray,
    pixels_per_mm: float,
    min_area_px: float = 200.0,
) -> PartMeasurements:
    """Measure width, height, area and orientation of the largest part."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")

    gray = to_gray(image)
    corners = order_corners(find_part_outline(gray, min_area_px))

    vectors = np.roll(corners, -1, axis=0) - corners
    sides = np.linalg.norm(vectors, axis=1)
    edge_a = (sides[0] + sides[2]) / 2.0
    edge_b = (sides[1] + sides[3]) / 2.0

    # Width is the longer edge, so the angle refers to the long axis.
    if edge_a >= edge_b:
        width_px, height_px = edge_a, edge_b
        angle_deg = math.degrees(math.atan2(vectors[0][1], vectors[0][0]))
    else:
        width_px, height_px = edge_b, edge_a
        angle_deg = math.degrees(math.atan2(vectors[1][1], vectors[1][0]))

    angle_deg = (angle_deg + 90.0) % 180.0 - 90.0  # range (-90, 90]
    area_px2 = float(cv2.contourArea(corners.astype(np.float32)))
    scale_sq = float(pixels_per_mm) ** 2

    return PartMeasurements(
        width_px=float(width_px),
        height_px=float(height_px),
        width_mm=width_px / pixels_per_mm,
        height_mm=height_px / pixels_per_mm,
        area_px2=area_px2,
        area_mm2=area_px2 / scale_sq,
        angle_deg=float(angle_deg),
        corners_px=corners,
    )


def check_tolerances(
    measurements: PartMeasurements,
    tolerances: Mapping[str, Mapping[str, float]],
) -> ToleranceReport:
    """Compare measured features with target values and tolerances (mm)."""
    measured = measurements.values_mm()
    results: List[FeatureResult] = []

    for name, spec in tolerances.items():
        if name not in measured:
            raise KeyError(
                f"unknown feature {name!r}; known features: {sorted(measured)}"
            )
        if "target_mm" not in spec or "tolerance_mm" not in spec:
            raise KeyError(f"feature {name!r} needs 'target_mm' and 'tolerance_mm'")
        target = float(spec["target_mm"])
        tolerance = float(spec["tolerance_mm"])
        if tolerance < 0:
            raise ValueError(f"tolerance for {name!r} must not be negative")
        value = measured[name]
        error = value - target
        results.append(
            FeatureResult(
                name=name,
                target_mm=target,
                tolerance_mm=tolerance,
                measured_mm=value,
                error_mm=error,
                passed=abs(error) <= tolerance,
            )
        )
    return ToleranceReport(results)
