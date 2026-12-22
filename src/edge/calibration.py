"""Camera calibration, lens undistortion and ArUco pixel-to-millimetre scaling.

The camera model (intrinsics and lens distortion) comes from a checkerboard
calibration saved in ``configs/camera_matrix.yaml``. The pixel-to-millimetre
scale comes from an ArUco marker of known size that lies in the same plane as
the part.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)


class CalibrationError(RuntimeError):
    """Raised when a calibration file or an ArUco marker cannot be used."""


@dataclass(frozen=True)
class CameraModel:
    """Intrinsic camera parameters and the ArUco scale reference."""

    image_size: Tuple[int, int]  # (width, height) in pixels
    camera_matrix: np.ndarray  # 3x3 float64
    dist_coeffs: np.ndarray  # (1, N) float64
    aruco_dictionary: str = "DICT_4X4_50"
    aruco_marker_id: int = 0
    aruco_marker_size_mm: float = 20.0


@dataclass(frozen=True)
class MarkerObservation:
    """One detected ArUco marker, in pixels of the undistorted image."""

    marker_id: int
    corners_px: np.ndarray  # (4, 2) float64
    center_px: np.ndarray  # (2,) float64
    side_px: float  # mean of the four side lengths


@dataclass(frozen=True)
class ScaleResult:
    """Pixel-to-millimetre scale measured from a marker."""

    pixels_per_mm: float
    marker: MarkerObservation


def load_camera_model(path: Union[str, Path]) -> CameraModel:
    """Read a camera model from a YAML file (see configs/camera_matrix.yaml)."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except OSError as exc:
        raise CalibrationError(f"cannot read camera file {path}: {exc}") from exc

    try:
        size = tuple(int(v) for v in data["image_size"])
        camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        dist_coeffs = np.asarray(data.get("dist_coeffs", []), dtype=np.float64).reshape(1, -1)
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"{path}: bad or missing key ({exc})") from exc

    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise CalibrationError(f"{path}: image_size must be [width, height]")
    if camera_matrix.shape != (3, 3):
        raise CalibrationError(f"{path}: camera_matrix must be 3x3, got {camera_matrix.shape}")

    aruco = data.get("aruco") or {}
    return CameraModel(
        image_size=(size[0], size[1]),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        aruco_dictionary=str(aruco.get("dictionary", "DICT_4X4_50")),
        aruco_marker_id=int(aruco.get("marker_id", 0)),
        aruco_marker_size_mm=float(aruco.get("marker_size_mm", 20.0)),
    )


def undistort(image: np.ndarray, model: CameraModel, keep_all_pixels: bool = False) -> np.ndarray:
    """Remove lens distortion.

    With ``keep_all_pixels=False`` the image is cropped to the region that is
    valid after undistortion, so no black border remains.
    """
    height, width = image.shape[:2]
    alpha = 1.0 if keep_all_pixels else 0.0
    new_matrix, roi = cv2.getOptimalNewCameraMatrix(
        model.camera_matrix, model.dist_coeffs, (width, height), alpha
    )
    result = cv2.undistort(image, model.camera_matrix, model.dist_coeffs, None, new_matrix)
    if not keep_all_pixels:
        x, y, w, h = roi
        if w > 0 and h > 0:
            result = result[y : y + h, x : x + w]
    return result


def _get_dictionary(name: str):
    if not hasattr(cv2, "aruco"):
        raise CalibrationError("this OpenCV build has no aruco module")
    try:
        dictionary_id = getattr(cv2.aruco, name)
    except AttributeError as exc:
        raise CalibrationError(f"unknown ArUco dictionary: {name}") from exc
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def detect_markers(image: np.ndarray, dictionary_name: str = "DICT_4X4_50") -> List[MarkerObservation]:
    """Find all ArUco markers in a BGR or grey image."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = _get_dictionary(dictionary_name)

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
    else:  # OpenCV < 4.7
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)

    if ids is None:
        return []

    observations: List[MarkerObservation] = []
    for marker_id, marker_corners in zip(ids.flatten(), corners):
        points = np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)
        sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        observations.append(
            MarkerObservation(
                marker_id=int(marker_id),
                corners_px=points,
                center_px=points.mean(axis=0),
                side_px=float(sides.mean()),
            )
        )
    return observations


def measure_scale(image: np.ndarray, model: CameraModel) -> ScaleResult:
    """Measure pixels per millimetre from the configured ArUco marker."""
    if model.aruco_marker_size_mm <= 0:
        raise CalibrationError("aruco_marker_size_mm must be positive")

    markers = detect_markers(image, model.aruco_dictionary)
    match = next((m for m in markers if m.marker_id == model.aruco_marker_id), None)
    if match is None:
        raise CalibrationError(
            f"ArUco marker {model.aruco_marker_id} of {model.aruco_dictionary} not found"
        )
    return ScaleResult(
        pixels_per_mm=match.side_px / model.aruco_marker_size_mm,
        marker=match,
    )


def pixels_to_mm(pixels: float, pixels_per_mm: float) -> float:
    """Convert a length in pixels to millimetres."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")
    return float(pixels) / float(pixels_per_mm)


def mm_to_pixels(mm: float, pixels_per_mm: float) -> float:
    """Convert a length in millimetres to pixels."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")
    return float(mm) * float(pixels_per_mm)


def calibrate_from_checkerboard(
    image_paths: Sequence[Union[str, Path]],
    pattern_size: Tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Estimate camera intrinsics from checkerboard images.

    ``pattern_size`` is the number of inner corners (columns, rows).
    Returns ``(rms_error_px, camera_matrix, dist_coeffs)``.
    """
    columns, rows = pattern_size
    object_template = np.zeros((columns * rows, 3), np.float32)
    object_template[:, :2] = (
        np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * float(square_size_mm)
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.001)

    object_points, image_points = [], []
    image_size = None
    for path in image_paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            logger.warning("skip unreadable image %s", path)
            continue
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not found:
            logger.warning("checkerboard %dx%d not found in %s", columns, rows, path)
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(object_template)
        image_points.append(refined)

    if len(image_points) < 3:
        raise CalibrationError(
            f"need at least 3 usable checkerboard images, got {len(image_points)}"
        )

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    return float(rms), camera_matrix, dist_coeffs
