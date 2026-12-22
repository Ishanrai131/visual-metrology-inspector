"""Tests for the part crop, heat map overlay and the inspection loop."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from edge.anomaly_detector import AnomalyResult
from edge.calibration import CameraModel, undistort
from edge.metrology import crop_part, part_bbox
from edge.pipeline import Inspector, annotate, overlay_heatmap

SCALE = 10.0


def bgr_rectangle(width: int = 640, height: int = 480) -> np.ndarray:
    """BGR image with one bright rectangle: 201 x 121 px span (about 20.1 x 12.1 mm)."""
    gray = np.full((height, width), 40, np.uint8)
    cv2.rectangle(gray, (180, 150), (380, 270), 220, thickness=-1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def camera_model() -> CameraModel:
    return CameraModel(
        image_size=(640, 480),
        camera_matrix=np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.zeros((1, 5)),
    )


def thresholds() -> dict:
    return {
        "features": {
            "width": {"target_mm": 20.0, "tolerance_mm": 0.5},
            "height": {"target_mm": 12.0, "tolerance_mm": 0.5},
        },
        "anomaly": {"score_threshold": 0.5, "mask_threshold": 0.5},
        "inspection": {
            "min_area_mm2": 0.0,
            "fail_on_dimensional": True,
            "fail_on_anomaly": True,
            "part_margin": 0.05,
            "heatmap_alpha": 0.45,
        },
    }


class FakeDetector:
    """Returns a fixed verdict and a heat map sized to the input crop."""

    score_threshold = 0.5

    def __init__(self, score: float, is_defect: bool):
        self.score_value = score
        self.is_defect = is_defect
        self.crop_shapes = []

    def score(self, image_bgr: np.ndarray) -> AnomalyResult:
        self.crop_shapes.append(image_bgr.shape[:2])
        height, width = image_bgr.shape[:2]
        heatmap = np.zeros((height, width), np.float32)
        heatmap[height // 4 : height // 2, width // 4 : width // 2] = 1.0
        return AnomalyResult(
            score=self.score_value,
            is_defect=self.is_defect,
            heatmap=heatmap,
            mask=heatmap >= 0.5,
        )


# --- bounding box and crop --------------------------------------------------


def test_part_bbox_without_margin():
    corners = np.array([[10, 10], [110, 10], [110, 60], [10, 60]], dtype=np.float64)
    assert part_bbox(corners, (480, 640)) == (10, 10, 100, 50)


def test_part_bbox_with_margin():
    corners = np.array([[20, 20], [120, 20], [120, 70], [20, 70]], dtype=np.float64)
    # 10% margin: 10 px on x, 5 px on y.
    assert part_bbox(corners, (480, 640), margin=0.1) == (10, 15, 120, 60)


def test_part_bbox_is_clipped_to_the_image():
    corners = np.array([[-5, -5], [650, -5], [650, 20], [-5, 20]], dtype=np.float64)
    x, y, w, h = part_bbox(corners, (480, 640))
    assert (x, y, w, h) == (0, 0, 640, 20)


def test_crop_part_returns_crop_and_box():
    image = np.zeros((480, 640, 3), np.uint8)
    image[10:60, 10:110] = 200
    corners = np.array([[10, 10], [110, 10], [110, 60], [10, 60]], dtype=np.float64)
    crop, box = crop_part(image, corners)
    assert box == (10, 10, 100, 50)
    assert crop.shape == (50, 100, 3)
    assert int(crop.mean()) == 200


# --- heat map overlay -------------------------------------------------------


def test_overlay_heatmap_blends_only_hot_pixels():
    frame = np.zeros((100, 100, 3), np.uint8)
    heatmap = np.zeros((50, 50), np.float32)
    heatmap[10:20, 10:20] = 1.0

    out = overlay_heatmap(frame.copy(), heatmap, (10, 10, 50, 50), alpha=0.5, min_weight=0.2)

    # Outside the box nothing changes.
    assert int(out[:10].max()) == 0
    assert int(out[:, :10].max()) == 0
    # Inside the hot spot the pixels are blended with the colour map.
    hot = out[10 + 10 + 5, 10 + 10 + 5]
    assert hot.max() > 0
    # Inside the box but cold (heat map 0) the pixels stay black.
    cold = out[10 + 45, 10 + 45]
    assert int(cold.max()) == 0


def test_overlay_heatmap_ignores_empty_box():
    frame = np.zeros((40, 40, 3), np.uint8)
    out = overlay_heatmap(
        frame.copy(), np.ones((10, 10), np.float32), (100, 100, 10, 10)
    )
    assert int(out.max()) == 0


# --- inspection loop --------------------------------------------------------


def test_inspector_crops_part_and_fails_on_anomaly():
    frame = bgr_rectangle()
    detector = FakeDetector(score=0.9, is_defect=True)
    inspector = Inspector(
        camera=camera_model(),
        thresholds=thresholds(),
        detector=detector,
        pixels_per_mm=SCALE,
    )

    result, annotated = inspector.process_frame(frame)

    # The detector saw the cropped part, not the full 640x480 frame.
    assert detector.crop_shapes
    crop_h, crop_w = detector.crop_shapes[0]
    assert 100 < crop_w < 640
    assert 60 < crop_h < 480

    assert result.passed is False
    assert result.anomaly_score == pytest.approx(0.9)
    assert any("anomaly" in reason for reason in result.reasons)
    # The annotated frame is the undistorted frame with overlays drawn on it.
    assert annotated.shape == undistort(frame, camera_model()).shape
    # The heat map overlay changed pixels in the annotated frame.
    assert np.any(annotated != undistort(frame, camera_model()))


def test_inspector_passes_clean_part():
    frame = bgr_rectangle()
    detector = FakeDetector(score=0.1, is_defect=False)
    inspector = Inspector(
        camera=camera_model(),
        thresholds=thresholds(),
        detector=detector,
        pixels_per_mm=SCALE,
    )

    result, annotated = inspector.process_frame(frame)
    assert result.passed is True
    assert result.reasons == []
    assert annotated.shape == undistort(frame, camera_model()).shape


def test_annotate_without_heatmap_keeps_frame_clean():
    frame = bgr_rectangle()
    inspector = Inspector(camera=camera_model(), thresholds=thresholds(), pixels_per_mm=SCALE)
    result, annotated = inspector.process_frame(frame)
    assert result.passed is True
    assert result.anomaly_score is None
    assert annotated.shape == undistort(frame, camera_model()).shape


def test_inspector_too_small_part_raises_measurement_error():
    frame = np.full((480, 640, 3), 40, np.uint8)
    inspector = Inspector(camera=camera_model(), thresholds=thresholds(), pixels_per_mm=SCALE)
    with pytest.raises(Exception):
        inspector.process_frame(frame)


def test_annotate_draws_heatmap_inside_box():
    from edge.metrology import measure_part, ToleranceReport

    frame = bgr_rectangle()
    measured = measure_part(frame, SCALE)
    heatmap = np.zeros((50, 80), np.float32)
    heatmap[:] = 1.0
    annotated = annotate(
        frame, measured, ToleranceReport([]), AnomalyResult(0.8, True, heatmap=heatmap),
        True, heatmap_box=(100, 100, 80, 50), heatmap_alpha=0.5,
    )
    assert np.any(annotated[100:150, 100:180] != frame[100:150, 100:180])
    assert np.array_equal(annotated[400:480, 400:640], frame[400:480, 400:640])


# --- cloud reporting on failure only ---------------------------------------


class FakeCloud:
    bucket = "metrology-defect-captures-test"

    def __init__(self):
        self.uploads = []

    def upload_defect_image(self, image_bytes, telemetry):
        self.uploads.append((image_bytes, telemetry))
        return f"defects/{telemetry.inspection_id}.jpg"


def test_pass_frames_are_not_uploaded():
    cloud = FakeCloud()
    inspector = Inspector(
        camera=camera_model(),
        thresholds=thresholds(),
        detector=FakeDetector(score=0.1, is_defect=False),
        cloud=cloud,
        pixels_per_mm=SCALE,
    )
    result, _ = inspector.process_frame(bgr_rectangle())
    assert result.passed is True
    assert cloud.uploads == []


def test_anomaly_fail_uploads_telemetry():
    cloud = FakeCloud()
    inspector = Inspector(
        camera=camera_model(),
        thresholds=thresholds(),
        detector=FakeDetector(score=0.9, is_defect=True),
        cloud=cloud,
        pixels_per_mm=SCALE,
    )
    result, _ = inspector.process_frame(bgr_rectangle())

    assert result.passed is False
    assert result.defect_type == "surface"
    assert result.image_key == f"defects/{result.inspection_id}.jpg"
    assert len(cloud.uploads) == 1
    image_bytes, telemetry = cloud.uploads[0]
    # The annotated frame was encoded in memory as JPEG.
    assert image_bytes[:2] == b"\xff\xd8"
    assert telemetry.status == "FAIL"
    assert telemetry.defect_type == "surface"
    assert telemetry.anomaly_score == pytest.approx(0.9)
    assert telemetry.part_id == "part"
    meta = telemetry.to_s3_metadata()
    assert meta["measured_mm"] == "20.09x12.09"
    assert meta["defect_type"] == "surface"
    assert meta["anomaly_score"] == "0.9000"


def test_dimensional_fail_uploads_dimensional_telemetry():
    cloud = FakeCloud()
    strict = thresholds()
    strict["features"]["width"]["target_mm"] = 40.0  # part measures about 20.1 mm
    inspector = Inspector(
        camera=camera_model(), thresholds=strict, cloud=cloud, pixels_per_mm=SCALE
    )
    result, _ = inspector.process_frame(bgr_rectangle())

    assert result.passed is False
    assert result.defect_type == "dimensional"
    assert len(cloud.uploads) == 1
    telemetry = cloud.uploads[0][1]
    assert telemetry.defect_type == "dimensional"
    assert telemetry.anomaly_score is None
    assert telemetry.to_s3_metadata()["anomaly_score"] == ""
    assert "width" in telemetry.to_s3_metadata()["reasons"]


def test_dimensional_and_surface_fail_has_both_types():
    cloud = FakeCloud()
    strict = thresholds()
    strict["features"]["width"]["target_mm"] = 40.0
    inspector = Inspector(
        camera=camera_model(),
        thresholds=strict,
        detector=FakeDetector(score=0.9, is_defect=True),
        cloud=cloud,
        pixels_per_mm=SCALE,
    )
    result, _ = inspector.process_frame(bgr_rectangle())
    assert result.defect_type == "dimensional+surface"
    assert cloud.uploads[0][1].to_s3_metadata()["defect_type"] == "dimensional+surface"


def test_cloud_error_does_not_stop_the_loop():
    class BrokenCloud(FakeCloud):
        def upload_defect_image(self, image_bytes, telemetry):
            raise RuntimeError("network down")

    inspector = Inspector(
        camera=camera_model(),
        thresholds=thresholds(),
        detector=FakeDetector(score=0.9, is_defect=True),
        cloud=BrokenCloud(),
        pixels_per_mm=SCALE,
    )
    result, annotated = inspector.process_frame(bgr_rectangle())
    assert result.passed is False
    assert result.image_key is None
    assert annotated.shape == undistort(bgr_rectangle(), camera_model()).shape
