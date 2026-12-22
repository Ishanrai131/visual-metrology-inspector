"""Main real-time inspection loop.

One frame goes through these steps:

1. Undistort the image with the camera model.
2. Get the pixel-to-millimetre scale from the ArUco marker (cached, refreshed
   every ``--calibration-interval`` frames, or fixed with ``--pixels-per-mm``).
3. Measure the part and check the dimensional tolerances.
4. Score surface anomalies with the ONNX model (optional).
5. Annotate the frame and show PASS or FAIL.
6. On FAIL: save the annotated image locally and upload it to S3. The S3
   upload triggers the AWS Lambda that writes DynamoDB and fires the alert.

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
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import yaml

from edge.anomaly_detector import AnomalyResult, DetectorConfig, OnnxAnomalyDetector
from edge.calibration import CameraModel, load_camera_model, measure_scale, undistort
from edge.metrology import (
    MeasurementError,
    PartMeasurements,
    ToleranceReport,
    check_tolerances,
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
    image_key: Optional[str] = None
    image_path: Optional[str] = None


def load_thresholds(path: Union[str, Path]) -> Dict[str, Any]:
    """Load configs/thresholds.yaml."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    if "features" not in data:
        raise ValueError(f"{path}: missing 'features' section")
    return data


def annotate(
    frame: np.ndarray,
    measurements: PartMeasurements,
    report: ToleranceReport,
    anomaly: Optional[AnomalyResult],
    passed: bool,
) -> np.ndarray:
    """Draw the part outline, dimensions and verdict on a copy of the frame."""
    out = frame.copy()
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
        anomaly = self.detector.score(frame) if self.detector is not None else None

        reasons: List[str] = []
        if self.fail_on_dimensional:
            for result in report.failures:
                reasons.append(
                    f"{result.name} {result.measured_mm:.2f} mm outside "
                    f"{result.target_mm:.2f} +/- {result.tolerance_mm:.2f} mm"
                )
        if anomaly is not None and self.fail_on_anomaly and anomaly.is_defect:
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
        )
        annotated = annotate(frame, measurements, report, anomaly, passed)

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
    parser.add_argument("--model", default=None, help="ONNX anomaly model (optional)")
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
        detector = OnnxAnomalyDetector(args.model, DetectorConfig(score_threshold=score_threshold))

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
