"""Main real-time inspection loop.

One frame goes through these steps:

1. Undistort the image with the camera model.
2. Get the pixel-to-millimetre scale from the ArUco marker (cached, refreshed
   every ``--calibration-interval`` frames, or fixed with ``--pixels-per-mm``).
3. Measure the part and check the dimensional tolerances.
4. Crop the part with its bounding box and score surface anomalies with the
   ONNX model (optional): 0..1 score, heat map and defect mask.
5. Blend the heat map onto the frame with cv2.addWeighted, annotate and show
   PASS or FAIL.
6. On FAIL only: encode the annotated frame in memory (cv2.imencode), save it
   locally and upload it to S3 with the telemetry metadata. The S3 upload
   triggers the AWS Lambda that writes DynamoDB and sends the alert.

Usage::

    python -m edge.pipeline --source 0 --model models/anomaly.onnx
"""
from __future__ import annotations

import argparse
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from edge.anomaly_detector import (
    AnomalyResult,
    DetectorConfig,
    OnnxAnomalyDetector,
    detector_config_from_yaml,
)
from edge.calibration import CameraModel, load_camera_model, measure_scale, undistort
from edge.metrology import (
    MeasurementError,
    PartMeasurements,
    ToleranceReport,
    check_tolerances,
    crop_part,
    measure_part,
)

logger = logging.getLogger(__name__)


@dataclass
class InspectionResult:
    """Outcome of one inspected frame."""

    inspection_id: str
    part_id: str
    timestamp: str
    passed: bool
    reasons: List[str]
    measurements_mm: Dict[str, float]
    anomaly_score: Optional[float]
    pixels_per_mm: float
    defect_type: str = "none"  # dimensional | surface | dimensional+surface | none
    image_key: Optional[str] = None
    image_path: Optional[str] = None


def defect_type(dimensional_fail: bool, surface_fail: bool) -> str:
    """Short label for cloud telemetry: dimensional, surface, both, or none."""
    parts = []
    if dimensional_fail:
        parts.append("dimensional")
    if surface_fail:
        parts.append("surface")
    return "+".join(parts) if parts else "none"


def load_thresholds(path: Union[str, Path]) -> Dict[str, Any]:
    """Load configs/thresholds.yaml."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    if "features" not in data:
        raise ValueError(f"{path}: missing 'features' section")
    return data


def overlay_heatmap(
    frame: np.ndarray,
    heatmap: np.ndarray,
    box: Tuple[int, int, int, int],
    alpha: float = 0.45,
    min_weight: float = 0.2,
) -> np.ndarray:
    """Blend a 0..1 anomaly heat map onto frame[y:y+h, x:x+w] with cv2.addWeighted.

    The blend is applied only where the heat map is at or above min_weight, so
    clean pixels keep their original value. The frame is changed in place.
    """
    x, y, w, h = (int(v) for v in box)
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_w, x + w), min(frame_h, y + h)
    if heatmap is None or x1 <= x0 or y1 <= y0:
        return frame

    region = frame[y0:y1, x0:x1]
    grid = np.asarray(heatmap, dtype=np.float32)
    grid = cv2.resize(grid, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    grid = np.clip(grid, 0.0, 1.0)
    color = cv2.applyColorMap((grid * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(region, 1.0 - alpha, color, alpha, 0.0)

    span = max(1e-6, 1.0 - min_weight)
    strength = np.clip((grid - min_weight) / span, 0.0, 1.0)[..., None]
    mixed = region.astype(np.float32) * (1.0 - strength) + blended.astype(np.float32) * strength
    frame[y0:y1, x0:x1] = np.clip(mixed, 0, 255).astype(np.uint8)
    return frame


def annotate(
    frame: np.ndarray,
    measurements: PartMeasurements,
    report: ToleranceReport,
    anomaly: Optional[AnomalyResult],
    passed: bool,
    heatmap_box: Optional[Tuple[int, int, int, int]] = None,
    heatmap_alpha: float = 0.45,
) -> np.ndarray:
    """Draw the heat map, part outline, dimensions and verdict on a copy of the frame."""
    out = frame.copy()
    if anomaly is not None and anomaly.heatmap is not None and heatmap_box is not None:
        overlay_heatmap(out, anomaly.heatmap, heatmap_box, alpha=heatmap_alpha)
    color = (60, 190, 60) if passed else (40, 40, 230)  # green / red (BGR)
    points = measurements.corners_px.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [points], True, color, 2)

    lines = [
        f"W {measurements.width_mm:.2f} mm   H {measurements.height_mm:.2f} mm",
        f"A {measurements.area_mm2:.1f} mm2   angle {measurements.angle_deg:.1f} deg",
    ]
    for result in report.failures:
        lines.append(
            f"{result.name}: {result.measured_mm:.2f} mm "
            f"(target {result.target_mm:.2f} +/- {result.tolerance_mm:.2f})"
        )
    if anomaly is not None:
        lines.append(f"anomaly score {anomaly.score:.3f}")
    lines.append("PASS" if passed else "FAIL")

    y = 28
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        y += 26
    return out


class Inspector:
    """Turns raw frames into measurements, verdicts and cloud reports."""

    def __init__(
        self,
        camera: CameraModel,
        thresholds: Dict[str, Any],
        detector: Optional[OnnxAnomalyDetector] = None,
        cloud: Any = None,
        pixels_per_mm: Optional[float] = None,
        calibration_interval: int = 30,
        output_dir: Optional[Union[str, Path]] = None,
        part_id: str = "part",
    ) -> None:
        self.camera = camera
        self.features = thresholds.get("features", {})
        inspection = thresholds.get("inspection", {})
        self.min_area_mm2 = float(inspection.get("min_area_mm2", 0.0))
        self.fail_on_dimensional = bool(inspection.get("fail_on_dimensional", True))
        self.fail_on_anomaly = bool(inspection.get("fail_on_anomaly", True))
        self.part_margin = float(inspection.get("part_margin", 0.05))
        self.heatmap_alpha = float(inspection.get("heatmap_alpha", 0.45))
        self.detector = detector
        self.cloud = cloud
        self.part_id = part_id
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self._fixed_scale = pixels_per_mm is not None
        self._pixels_per_mm: Optional[float] = (
            float(pixels_per_mm) if pixels_per_mm is not None else None
        )
        self.calibration_interval = max(1, int(calibration_interval))
        self._frames_since_scale = self.calibration_interval

    def _scale_for_frame(self, frame: np.ndarray) -> float:
        if self._fixed_scale:
            return float(self._pixels_per_mm)
        self._frames_since_scale += 1
        if self._pixels_per_mm is None or self._frames_since_scale >= self.calibration_interval:
            result = measure_scale(frame, self.camera)
            self._pixels_per_mm = result.pixels_per_mm
            self._frames_since_scale = 0
            logger.info("scale %.3f px/mm from marker %d", result.pixels_per_mm, result.marker.marker_id)
        return self._pixels_per_mm

    def process_frame(self, frame: np.ndarray) -> tuple:
        """Inspect one BGR frame. Returns (InspectionResult, annotated_frame)."""
        frame = undistort(frame, self.camera)
        pixels_per_mm = self._scale_for_frame(frame)
        min_area_px = self.min_area_mm2 * pixels_per_mm * pixels_per_mm

        measurements = measure_part(frame, pixels_per_mm, min_area_px=min_area_px)
        report = (
            check_tolerances(measurements, self.features) if self.features else ToleranceReport([])
        )
        anomaly = None
        heatmap_box = None
        if self.detector is not None:
            crop, heatmap_box = crop_part(frame, measurements.corners_px, self.part_margin)
            anomaly = self.detector.score(crop)

        dimensional_fail = bool(self.fail_on_dimensional and report.failures)
        surface_fail = bool(
            anomaly is not None and self.fail_on_anomaly and anomaly.is_defect
        )
        reasons: List[str] = []
        if dimensional_fail:
            for result in report.failures:
                reasons.append(
                    f"{result.name} {result.measured_mm:.2f} mm outside "
                    f"{result.target_mm:.2f} +/- {result.tolerance_mm:.2f} mm"
                )
        if surface_fail:
            reasons.append(
                f"surface anomaly score {anomaly.score:.3f} >= {self.detector.score_threshold:.3f}"
            )

        passed = not reasons
        now = datetime.now(timezone.utc)
        result = InspectionResult(
            inspection_id=f"{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}",
            part_id=self.part_id,
            timestamp=now.isoformat(),
            passed=passed,
            reasons=reasons,
            measurements_mm=measurements.values_mm(),
            anomaly_score=anomaly.score if anomaly is not None else None,
            pixels_per_mm=pixels_per_mm,
            defect_type=defect_type(dimensional_fail, surface_fail),
        )
        annotated = annotate(
            frame,
            measurements,
            report,
            anomaly,
            passed,
            heatmap_box=heatmap_box,
            heatmap_alpha=self.heatmap_alpha,
        )

        # Only FAIL frames are saved and uploaded; PASS frames stay local.
        if not passed:
            self._report_failure(result, annotated)
        return result, annotated

    def _report_failure(self, result: InspectionResult, annotated: np.ndarray) -> None:
        ok, buffer = cv2.imencode(".jpg", annotated)
        if not ok:
            logger.error("could not encode annotated image for %s", result.inspection_id)
            return
        image_bytes = buffer.tobytes()

        if self.output_dir:
            path = self.output_dir / f"{result.inspection_id}.jpg"
            path.write_bytes(image_bytes)
            result.image_path = str(path)

        if self.cloud is not None:
            from cloud.aws_client import DefectTelemetry

            telemetry = DefectTelemetry(
                inspection_id=result.inspection_id,
                part_id=result.part_id,
                timestamp=result.timestamp,
                defect_type=result.defect_type,
                width_mm=result.measurements_mm.get("width", 0.0),
                height_mm=result.measurements_mm.get("height", 0.0),
                area_mm2=result.measurements_mm.get("area", 0.0),
                anomaly_score=result.anomaly_score,
                reasons=result.reasons,
                pixels_per_mm=result.pixels_per_mm,
            )
            try:
                result.image_key = self.cloud.upload_defect_image(image_bytes, telemetry)
                logger.info("uploaded defect image to s3://%s/%s", self.cloud.bucket, result.image_key)
            except Exception:  # keep the live loop running when the network fails
                logger.exception("cloud upload failed for %s", result.inspection_id)

    def run(
        self,
        source: Union[int, str],
        max_frames: Optional[int] = None,
        display: bool = True,
    ) -> List[InspectionResult]:
        """Inspect frames from a camera index, video file or image file."""
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")

        results: List[InspectionResult] = []
        window = "Visual Metrology Inspector"
        try:
            while max_frames is None or len(results) < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                try:
                    result, annotated = self.process_frame(frame)
                except MeasurementError as exc:
                    logger.warning("frame %d skipped: %s", len(results), exc)
                    continue
                except Exception as exc:  # marker not found and similar
                    logger.warning("frame %d skipped: %s", len(results), exc)
                    continue

                results.append(result)
                logger.info(
                    "%s %s %s",
                    result.inspection_id,
                    "PASS" if result.passed else "FAIL",
                    "; ".join(result.reasons) if result.reasons else "ok",
                )
                if display:
                    cv2.imshow(window, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            capture.release()
            if display:
                cv2.destroyAllWindows()
        return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-time visual metrology inspection")
    parser.add_argument("--source", default="0", help="camera index, video path or image path")
    parser.add_argument("--camera-config", default="configs/camera_matrix.yaml")
    parser.add_argument("--thresholds", default="configs/thresholds.yaml")
    parser.add_argument(
        "--model", default=None, help="ONNX anomaly model (optional)"
    )
    parser.add_argument(
        "--model-config",
        default=None,
        help="anomaly model config YAML (default: anomaly_config.yaml next to the model)",
    )
    parser.add_argument("--pixels-per-mm", type=float, default=None, help="fixed scale, skip ArUco")
    parser.add_argument("--calibration-interval", type=int, default=30)
    parser.add_argument("--output-dir", default="reports/defects")
    parser.add_argument("--part-id", default="part")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--no-cloud", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> List[InspectionResult]:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    camera = load_camera_model(args.camera_config)
    thresholds = load_thresholds(args.thresholds)

    detector = None
    if args.model:
        score_threshold = float(thresholds.get("anomaly", {}).get("score_threshold", 0.5))
        config_path = Path(args.model_config) if args.model_config else Path(args.model).with_name(
            "anomaly_config.yaml"
        )
        if config_path.is_file():
            config = detector_config_from_yaml(config_path, score_threshold=score_threshold)
        else:
            logger.info("no model config at %s; using defaults", config_path)
            config = DetectorConfig(score_threshold=score_threshold)
        detector = OnnxAnomalyDetector(args.model, config)

    cloud = None
    if not args.no_cloud and os.environ.get("AWS_S3_BUCKET"):
        from cloud.aws_client import AwsCloudClient

        cloud = AwsCloudClient.from_env()

    inspector = Inspector(
        camera=camera,
        thresholds=thresholds,
        detector=detector,
        cloud=cloud,
        pixels_per_mm=args.pixels_per_mm,
        calibration_interval=args.calibration_interval,
        output_dir=args.output_dir,
        part_id=args.part_id,
    )
    source: Union[int, str] = int(args.source) if str(args.source).isdigit() else args.source
    return inspector.run(source, max_frames=args.max_frames, display=not args.no_display)


if __name__ == "__main__":
    main()
