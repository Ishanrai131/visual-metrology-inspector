"""Unit tests for the pixel-to-millimetre math and the metrology module."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from edge.calibration import (
    CameraModel,
    CalibrationError,
    load_camera_model,
    make_aruco_marker_image,
    make_checkerboard_image,
    measure_scale,
    mm_to_pixels,
    pixels_to_mm,
    save_camera_model,
)
from edge.metrology import (
    MeasurementError,
    check_tolerances,
    measure_part,
    order_corners,
)

SCALE = 10.0  # pixels per mm used by the synthetic tests


def rectangle_image(
    width: int = 640,
    height: int = 480,
    part: tuple = (200, 120),
    origin: tuple = (180, 150),
) -> np.ndarray:
    """Dark image with one bright rectangle. Its span is part_w+1 x part_h+1 px."""
    image = np.full((height, width), 40, np.uint8)
    x, y = origin
    w, h = part
    cv2.rectangle(image, (x, y), (x + w, y + h), 220, thickness=-1)
    return image


def aruco_image(marker_px: int = 200, margin_px: int = 60) -> np.ndarray:
    """White image with one DICT_4X4_50 marker, ID 0, centred."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, marker_px)
    canvas = np.full(
        (marker_px + 2 * margin_px, marker_px + 2 * margin_px), 255, np.uint8
    )
    canvas[margin_px : margin_px + marker_px, margin_px : margin_px + marker_px] = marker
    return canvas


def camera_model() -> CameraModel:
    return CameraModel(
        image_size=(640, 480),
        camera_matrix=np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.zeros((1, 5)),
        aruco_marker_size_mm=50.0,
    )


# --- pixel-to-mm math -------------------------------------------------------


def test_pixels_to_mm():
    assert pixels_to_mm(250.0, 10.0) == pytest.approx(25.0)
    assert pixels_to_mm(0.0, 10.0) == 0.0


def test_mm_to_pixels_round_trip():
    pixels = 123.4
    assert mm_to_pixels(pixels_to_mm(pixels, SCALE), SCALE) == pytest.approx(pixels)


def test_scale_must_be_positive():
    with pytest.raises(ValueError):
        pixels_to_mm(10.0, 0.0)
    with pytest.raises(ValueError):
        mm_to_pixels(10.0, -1.0)


# --- ArUco scale ------------------------------------------------------------


def test_scale_from_aruco_marker():
    result = measure_scale(aruco_image(marker_px=200), camera_model())
    # Side 200 px -> perimeter 800 px; real perimeter 4 * 50 mm = 200 mm.
    assert result.marker.perimeter_px == pytest.approx(800.0, abs=8.0)
    assert result.marker.side_px == pytest.approx(result.marker.perimeter_px / 4.0)
    assert result.pixels_per_mm == pytest.approx(4.0, abs=0.2)
    assert result.marker.marker_id == 0


def test_measure_scale_raises_without_marker():
    blank = np.full((480, 640), 255, np.uint8)
    with pytest.raises(CalibrationError):
        measure_scale(blank, camera_model())


def test_measure_scale_uses_marker_size():
    small = camera_model()
    big = CameraModel(
        image_size=small.image_size,
        camera_matrix=small.camera_matrix,
        dist_coeffs=small.dist_coeffs,
        aruco_marker_id=0,
        aruco_marker_size_mm=100.0,
    )
    image = aruco_image(marker_px=200)
    # Twice the real marker size (perimeter 400 mm) gives half the scale.
    assert measure_scale(image, small).pixels_per_mm == pytest.approx(
        measure_scale(image, big).pixels_per_mm * 2.0, rel=1e-6
    )


def test_printable_targets_detect():
    model = camera_model()
    checker = make_checkerboard_image((9, 6), square_size_mm=25.0, dpi=100)
    found, _ = cv2.findChessboardCorners(checker, (9, 6))
    assert found
    marker = make_aruco_marker_image(50.0, "DICT_4X4_50", 0, dpi=100)
    assert measure_scale(marker, model).pixels_per_mm > 0


def test_save_and_load_camera_model(tmp_path):
    original = camera_model()
    path = save_camera_model(
        tmp_path / "camera_matrix.yaml",
        image_size=(640, 480),
        camera_matrix=original.camera_matrix,
        dist_coeffs=original.dist_coeffs,
        aruco_dictionary="DICT_4X4_50",
        aruco_marker_id=0,
        aruco_marker_size_mm=50.0,
    )
    loaded = load_camera_model(path)
    assert loaded.image_size == (640, 480)
    assert np.allclose(loaded.camera_matrix, original.camera_matrix)
    assert loaded.dist_coeffs.shape == (1, 5)
    assert loaded.aruco_marker_size_mm == 50.0
    assert loaded.aruco_marker_id == 0


# --- dimensional measurement ------------------------------------------------


def test_measure_rectangle_dimensions():
    image = rectangle_image(part=(200, 120))
    measured = measure_part(image, SCALE)

    # Drawn span is 201 x 121 px -> about 20.1 x 12.1 mm at 10 px/mm,
    # and an area of about 243 mm2.
    assert measured.width_mm == pytest.approx(20.0, abs=0.25)
    assert measured.height_mm == pytest.approx(12.0, abs=0.25)
    assert measured.area_mm2 == pytest.approx(20.1 * 12.1, abs=1.5)
    assert measured.angle_deg == pytest.approx(0.0, abs=1.0)


def test_scale_change_halves_millimetres():
    image = rectangle_image()
    at_10 = measure_part(image, 10.0)
    at_20 = measure_part(image, 20.0)

    assert at_10.width_mm == pytest.approx(2.0 * at_20.width_mm)
    assert at_10.height_mm == pytest.approx(2.0 * at_20.height_mm)
    assert at_10.area_mm2 == pytest.approx(4.0 * at_20.area_mm2)


def test_measure_rejects_bad_scale():
    with pytest.raises(ValueError):
        measure_part(rectangle_image(), 0.0)


def test_measure_raises_when_no_part():
    blank = np.full((480, 640), 30, np.uint8)
    with pytest.raises(MeasurementError):
        measure_part(blank, SCALE)


def test_rotated_rectangle_is_measured():
    image = np.full((480, 640), 40, np.uint8)
    box = cv2.boxPoints(((320, 240), (200, 120), 30.0))
    cv2.fillPoly(image, [box.astype(np.int32)], 220)
    measured = measure_part(image, SCALE)

    assert measured.width_mm == pytest.approx(20.0, abs=0.4)
    assert measured.height_mm == pytest.approx(12.0, abs=0.4)
    # Image y axis points down, so a positive angle is clockwise on screen.
    assert measured.angle_deg == pytest.approx(30.0, abs=2.0)


def test_order_corners_is_clockwise():
    points = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], dtype=float)
    rng = np.random.default_rng(0)
    shuffled = points[rng.permutation(4)]
    ordered = order_corners(shuffled)
    # Clockwise in image coordinates (y down): cross product of consecutive
    # edge vectors is positive.
    for i in range(4):
        a, b, c = ordered[i], ordered[(i + 1) % 4], ordered[(i + 2) % 4]
        assert np.cross(b - a, c - b) > 0


# --- tolerances -------------------------------------------------------------


def test_tolerances_pass_and_fail():
    measured = measure_part(rectangle_image(part=(200, 120)), SCALE)  # ~20.1 x 12.1 mm

    loose = check_tolerances(
        measured,
        {
            "width": {"target_mm": 20.0, "tolerance_mm": 0.5},
            "height": {"target_mm": 12.0, "tolerance_mm": 0.5},
        },
    )
    assert loose.passed
    assert loose.failures == []

    tight = check_tolerances(measured, {"width": {"target_mm": 25.0, "tolerance_mm": 0.5}})
    assert not tight.passed
    failure = tight.failures[0]
    assert failure.name == "width"
    assert failure.target_mm == 25.0
    assert failure.error_mm == pytest.approx(measured.width_mm - 25.0)
    assert failure.error_mm < 0


def test_tolerance_negative_is_rejected():
    measured = measure_part(rectangle_image(), SCALE)
    with pytest.raises(ValueError):
        check_tolerances(measured, {"width": {"target_mm": 20.0, "tolerance_mm": -1.0}})


def test_tolerance_needs_target_and_tolerance():
    measured = measure_part(rectangle_image(), SCALE)
    with pytest.raises(KeyError):
        check_tolerances(measured, {"width": {"nominal": 20.0, "tolerance": 0.5}})


def test_unknown_feature_is_rejected():
    measured = measure_part(rectangle_image(), SCALE)
    with pytest.raises(KeyError):
        check_tolerances(measured, {"diagonal": {"target_mm": 10.0, "tolerance_mm": 0.1}})
