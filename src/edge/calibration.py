"""Camera calibration, lens undistortion and ArUco pixel-to-millimetre scaling.

The camera model (intrinsics and lens distortion) comes from a checkerboard
calibration saved in ``configs/camera_matrix.yaml``. The pixel-to-millimetre
scale comes from an ArUco marker of known size that lies in the same plane as
the part:

    pixels_per_mm = marker_perimeter_px / marker_perimeter_mm

The perimeter (sum of the four sides) is more stable than one side, because
it averages the noise of all four corners. A 50 mm marker has a real-world
perimeter of 200 mm.

Command line::

    python -m edge.calibration targets          # printable checkerboard + marker
    python -m edge.calibration calibrate        # photos -> configs/camera_matrix.yaml
    python -m edge.calibration scale --image photo.jpg
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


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
    aruco_marker_size_mm: float = 50.0


@dataclass(frozen=True)
class MarkerObservation:
    """One detected ArUco marker, in pixels of the undistorted image."""

    marker_id: int
    corners_px: np.ndarray  # (4, 2) float64
    center_px: np.ndarray  # (2,) float64
    perimeter_px: float  # sum of the four side lengths
    side_px: float  # perimeter_px / 4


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
        aruco_marker_size_mm=float(aruco.get("marker_size_mm", 50.0)),
    )


def save_camera_model(
    path: Union[str, Path],
    image_size: Tuple[int, int],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    aruco_dictionary: str = "DICT_4X4_50",
    aruco_marker_id: int = 0,
    aruco_marker_size_mm: float = 50.0,
) -> Path:
    """Write intrinsics and the ArUco reference to a YAML file."""
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise CalibrationError(f"camera_matrix must be 3x3, got {matrix.shape}")

    data = {
        "image_size": [int(image_size[0]), int(image_size[1])],
        "camera_matrix": [[float(v) for v in row] for row in matrix],
        "dist_coeffs": [float(v) for v in np.asarray(dist_coeffs, dtype=np.float64).ravel()],
        "aruco": {
            "dictionary": str(aruco_dictionary),
            "marker_id": int(aruco_marker_id),
            "marker_size_mm": float(aruco_marker_size_mm),
        },
    }
    header = (
        "# Camera intrinsics, lens distortion and ArUco scale reference.\n"
        "# Written by: python -m edge.calibration calibrate\n"
        "# pixels_per_mm = marker_perimeter_px / (4 * aruco.marker_size_mm)\n"
    )
    path = Path(path)
    path.write_text(header + yaml.safe_dump(data, sort_keys=False))
    return path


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
        perimeter = float(sides.sum())
        observations.append(
            MarkerObservation(
                marker_id=int(marker_id),
                corners_px=points,
                center_px=points.mean(axis=0),
                perimeter_px=perimeter,
                side_px=perimeter / 4.0,
            )
        )
    return observations


def measure_scale(image: np.ndarray, model: CameraModel) -> ScaleResult:
    """Measure pixels per millimetre from the configured ArUco marker.

    ``pixels_per_mm = marker_perimeter_px / (4 * marker_size_mm)``.
    A 50 mm marker has a real-world perimeter of 200 mm.
    """
    if model.aruco_marker_size_mm <= 0:
        raise CalibrationError("aruco_marker_size_mm must be positive")

    markers = detect_markers(image, model.aruco_dictionary)
    match = next((m for m in markers if m.marker_id == model.aruco_marker_id), None)
    if match is None:
        raise CalibrationError(
            f"ArUco marker {model.aruco_marker_id} of {model.aruco_dictionary} not found"
        )
    real_perimeter_mm = 4.0 * model.aruco_marker_size_mm
    return ScaleResult(
        pixels_per_mm=match.perimeter_px / real_perimeter_mm,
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
) -> Tuple[float, np.ndarray, np.ndarray, Tuple[int, int]]:
    """Estimate camera intrinsics from checkerboard photos.

    ``pattern_size`` is the number of inner corners (columns, rows); use 15 to
    20 photos of the same board from different angles.
    Returns ``(rms_error_px, camera_matrix, dist_coeffs, image_size)``.
    """
    columns, rows = pattern_size
    if columns < 2 or rows < 2:
        raise CalibrationError("pattern_size needs at least 2x2 inner corners")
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
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != image_size:
            logger.warning("skip %s: size differs from the first photo", path)
            continue
        found, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not found:
            logger.warning("checkerboard %dx%d not found in %s", columns, rows, path)
            continue
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(object_template)
        image_points.append(refined)

    if len(image_points) < 3:
        raise CalibrationError(
            f"need at least 3 usable checkerboard photos, got {len(image_points)}"
        )

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    return float(rms), camera_matrix, dist_coeffs, image_size  # type: ignore[return-value]


# --- printable targets ------------------------------------------------------


def _pixels_for_mm(mm: float, dpi: int) -> int:
    return max(1, int(round(mm / 25.4 * dpi)))


def make_checkerboard_image(
    pattern_size: Tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
    dpi: int = 300,
) -> np.ndarray:
    """White image with a black/white checkerboard (pattern_size inner corners)."""
    columns, rows = pattern_size
    squares_x, squares_y = columns + 1, rows + 1
    square_px = _pixels_for_mm(square_size_mm, dpi)
    board = np.full((squares_y * square_px, squares_x * square_px), 255, np.uint8)
    for row in range(squares_y):
        for col in range(squares_x):
            if (row + col) % 2 == 1:
                y0, x0 = row * square_px, col * square_px
                board[y0 : y0 + square_px, x0 : x0 + square_px] = 0
    # Quiet border of one square so the board separates from the background.
    border = np.full(
        (board.shape[0] + square_px * 2, board.shape[1] + square_px * 2), 255, np.uint8
    )
    border[square_px : square_px + board.shape[0], square_px : square_px + board.shape[1]] = board
    return border


def make_aruco_marker_image(
    marker_size_mm: float = 50.0,
    dictionary_name: str = "DICT_4X4_50",
    marker_id: int = 0,
    dpi: int = 300,
) -> np.ndarray:
    """Printable ArUco marker. The black square itself is marker_size_mm wide."""
    marker_px = _pixels_for_mm(marker_size_mm, dpi)
    dictionary = _get_dictionary(dictionary_name)
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), marker_px)
    else:  # OpenCV < 4.7
        marker = cv2.aruco.drawMarker(dictionary, int(marker_id), marker_px)
    margin = max(8, marker_px // 4)
    canvas = np.full((marker_px + 2 * margin, marker_px + 2 * margin), 255, np.uint8)
    canvas[margin : margin + marker_px, margin : margin + marker_px] = marker
    return canvas


# --- command line -----------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m edge.calibration",
        description="Camera calibration, ArUco scale and printable targets",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    calibrate = sub.add_parser(
        "calibrate", help="checkerboard photos -> configs/camera_matrix.yaml"
    )
    calibrate.add_argument("--images-dir", default="data/calibration_boards")
    calibrate.add_argument("--pattern-cols", type=int, default=9, help="inner corners along width")
    calibrate.add_argument("--pattern-rows", type=int, default=6, help="inner corners along height")
    calibrate.add_argument("--square-mm", type=float, default=25.0)
    calibrate.add_argument("--output", default="configs/camera_matrix.yaml")
    calibrate.add_argument("--aruco-dictionary", default="DICT_4X4_50")
    calibrate.add_argument("--aruco-marker-id", type=int, default=0)
    calibrate.add_argument("--aruco-marker-mm", type=float, default=50.0)

    targets = sub.add_parser(
        "targets", help="write a printable checkerboard and ArUco marker (PNG)"
    )
    targets.add_argument("--out-dir", default="data/targets")
    targets.add_argument("--square-mm", type=float, default=25.0)
    targets.add_argument("--marker-mm", type=float, default=50.0)
    targets.add_argument("--dictionary", default="DICT_4X4_50")
    targets.add_argument("--marker-id", type=int, default=0)
    targets.add_argument("--dpi", type=int, default=300)

    scale = sub.add_parser("scale", help="measure pixels_per_mm from one photo")
    scale.add_argument("--image", required=True)
    scale.add_argument("--camera-config", default="configs/camera_matrix.yaml")
    return parser


def _calibrate_command(args: argparse.Namespace) -> None:
    images = sorted(
        path
        for path in Path(args.images_dir).iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    ) if Path(args.images_dir).is_dir() else []
    if not images:
        raise CalibrationError(f"no photos found in {args.images_dir}")
    if len(images) < 15:
        logger.warning("only %d photos found; 15 to 20 give a better calibration", len(images))
    elif len(images) > 20:
        logger.warning("%d photos found; 15 to 20 are usually enough", len(images))

    rms, camera_matrix, dist_coeffs, image_size = calibrate_from_checkerboard(
        images,
        pattern_size=(args.pattern_cols, args.pattern_rows),
        square_size_mm=args.square_mm,
    )
    if rms > 1.0:
        logger.warning("RMS reprojection error is %.3f px; above 1 px is high", rms)
    output = save_camera_model(
        args.output,
        image_size=image_size,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        aruco_dictionary=args.aruco_dictionary,
        aruco_marker_id=args.aruco_marker_id,
        aruco_marker_size_mm=args.aruco_marker_mm,
    )
    print(f"photos used: {len(images)}")
    print(f"RMS reprojection error: {rms:.4f} px")
    print("camera_matrix:", np.round(camera_matrix, 4).tolist())
    print("dist_coeffs:", np.round(dist_coeffs.ravel(), 6).tolist())
    print(f"saved {output}")


def _targets_command(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cols, rows = 9, 6
    checker = make_checkerboard_image((cols, rows), args.square_mm, args.dpi)
    checker_path = out_dir / f"checkerboard_{cols}x{rows}_{args.square_mm:g}mm.png"
    cv2.imwrite(str(checker_path), checker)

    marker = make_aruco_marker_image(
        args.marker_mm, args.dictionary, args.marker_id, args.dpi
    )
    marker_path = out_dir / (
        f"aruco_{args.dictionary.lower()}_{args.marker_id}_{args.marker_mm:g}mm.png"
    )
    cv2.imwrite(str(marker_path), marker)

    print(f"wrote {checker_path} ({checker.shape[1]}x{checker.shape[0]} px)")
    print(f"wrote {marker_path} ({marker.shape[1]}x{marker.shape[0]} px)")
    print(
        f"print at 100% scale (no fit-to-page): checkerboard inner corners {cols}x{rows}, "
        f"square {args.square_mm:g} mm; marker side {args.marker_mm:g} mm "
        f"(perimeter {4 * args.marker_mm:g} mm)"
    )


def _scale_command(args: argparse.Namespace) -> None:
    model = load_camera_model(args.camera_config)
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise CalibrationError(f"cannot read image {args.image}")
    result = measure_scale(undistort(image, model), model)
    real_perimeter = 4.0 * model.aruco_marker_size_mm
    print(f"marker id: {result.marker.marker_id}")
    print(f"marker perimeter: {result.marker.perimeter_px:.2f} px ({real_perimeter:g} mm)")
    print(f"pixels_per_mm: {result.pixels_per_mm:.4f}")
    print(f"1 mm = {result.pixels_per_mm:.4f} px; 1 px = {1.0 / result.pixels_per_mm:.4f} mm")


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "calibrate":
            _calibrate_command(args)
        elif args.command == "targets":
            _targets_command(args)
        elif args.command == "scale":
            _scale_command(args)
    except CalibrationError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
