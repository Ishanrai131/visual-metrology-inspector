"""Measure edge speed and calibration accuracy on this machine.

This script gives the numbers in the README benchmark table. It uses
synthetic 1280x720 frames (bright part on a dark table) and the same code the
live pipeline runs.

Usage::

    python scripts/benchmark.py            # human readable
    python scripts/benchmark.py --markdown # table rows for README.md
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_demo import build_scratch_model, draw_part  # noqa: E402

from edge.anomaly_detector import DetectorConfig, OnnxAnomalyDetector  # noqa: E402
from edge.calibration import load_camera_model, undistort  # noqa: E402
from edge.metrology import measure_part  # noqa: E402
from edge.pipeline import Inspector, load_thresholds  # noqa: E402

SCALE = 10.0


def cpu_name() -> str:
    if sys.platform == "darwin":
        import subprocess

        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def measure_fps(inspector: Inspector, frame: np.ndarray, runs: int = 60) -> float:
    for _ in range(5):
        inspector.process_frame(frame)
    start = time.perf_counter()
    for _ in range(runs):
        inspector.process_frame(frame)
    elapsed = time.perf_counter() - start
    return runs / elapsed


def calibration_errors() -> List[float]:
    camera = load_camera_model(ROOT / "configs" / "camera_matrix.yaml")
    errors: List[float] = []
    rng = np.random.default_rng(7)
    for width_mm in (25, 30, 35, 40, 45, 50):
        for height_mm in (10, 15, 20, 25, 30, 35):
            if height_mm >= width_mm:
                continue  # width is the long edge in metrology.py
            frame = draw_part(float(width_mm), float(height_mm), False)
            # Real camera noise: small Gaussian grain on the whole frame.
            noise = rng.normal(0.0, 3.0, frame.shape[:2]).astype(np.float32)
            noisy = np.clip(frame.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
            clean = undistort(noisy, camera)
            measured = measure_part(clean, SCALE, min_area_px=200.0)
            errors.append(abs(measured.width_mm - width_mm))
            errors.append(abs(measured.height_mm - height_mm))
    return errors


def lambda_local_times() -> Tuple[float, List[float]]:
    """Return (module import seconds, handler run seconds list) with fake AWS."""
    start = time.perf_counter()
    spec = importlib.util.spec_from_file_location(
        "lambda_function_bench", ROOT / "infrastructure" / "lambda_function.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import_time = time.perf_counter() - start

    metadata = {
        "inspection_id": "20261222T120000-abc123",
        "part_id": "bracket-07",
        "timestamp": "2026-12-22T12:00:00+00:00",
        "status": "FAIL",
        "defect_type": "dimensional+surface",
        "measured_mm": "43.09x30.09",
        "width_mm": "43.0900",
        "height_mm": "30.0900",
        "area_mm2": "1296.0000",
        "anomaly_score": "0.8675",
        "pixels_per_mm": "10.0000",
        "reasons": "width 43.09 mm outside 40.00 +/- 0.50 mm; surface anomaly score 0.867 >= 0.500",
    }

    class FakeS3:
        def head_object(self, Bucket, Key):
            return {"Metadata": dict(metadata), "ContentLength": 47228}

    class FakeTable:
        def put_item(self, Item):
            return {}

    class FakeDynamo:
        def Table(self, name):
            return FakeTable()

    module._s3 = FakeS3()
    module._dynamodb = FakeDynamo()
    module._sns = object()  # not called: SNS_TOPIC_ARN is unset
    import os

    os.environ.pop("SNS_TOPIC_ARN", None)
    os.environ.pop("SLACK_WEBHOOK_URL", None)

    event = {
        "Records": [
            {
                "eventTime": "2026-12-22T12:00:01Z",
                "s3": {
                    "bucket": {"name": "metrology-defect-captures-test"},
                    "object": {"key": "defects/2026/12/22/bracket-07/20261222T120000-abc123.jpg"},
                },
            }
        ]
    }
    runs = []
    for _ in range(30):
        t0 = time.perf_counter()
        module.handler(event)
        runs.append(time.perf_counter() - t0)
    return import_time, runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the edge pipeline")
    parser.add_argument("--markdown", action="store_true", help="print README table rows")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    camera = load_camera_model(ROOT / "configs" / "camera_matrix.yaml")
    thresholds = load_thresholds(ROOT / "configs" / "thresholds.yaml")
    frame = draw_part(40.0, 30.0, False)

    metrology_only = Inspector(camera=camera, thresholds=thresholds, pixels_per_mm=SCALE)
    fps_metrology = measure_fps(metrology_only, frame)

    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "scratch.onnx"
        build_scratch_model(model)
        detector = OnnxAnomalyDetector(
            model, DetectorConfig(input_size=(224, 224), normalization="unit", score_scale=0.9)
        )
        with_model = Inspector(
            camera=camera, thresholds=thresholds, detector=detector, pixels_per_mm=SCALE
        )
        fps_model = measure_fps(with_model, frame)

        # End-to-end FAIL frame with image encode.
        fail_frame = draw_part(43.0, 30.0, True)
        start = time.perf_counter()
        for _ in range(30):
            with_model.process_frame(fail_frame)
        fail_ms = (time.perf_counter() - start) / 30 * 1000

    errors = calibration_errors()
    import_time, handler_runs = lambda_local_times()

    machine = f"{cpu_name()}, {platform.system()} {platform.release()}, Python {platform.python_version()}"
    if args.markdown:
        print(f"| Edge FPS, metrology only (1280x720, CPU) | {fps_metrology:.0f} FPS | {machine} |")
        print(
            f"| Edge FPS, metrology + ONNX detector (1280x720, CPU) | {fps_model:.0f} FPS "
            f"({fail_ms:.0f} ms per FAIL frame incl. JPEG encode) | {machine} |"
        )
        print(
            f"| Synthetic calibration error (30 sizes, 10-50 mm, 10 px/mm) | "
            f"mean {statistics.mean(errors):.3f} mm, max {max(errors):.3f} mm | "
            f"measure_part on 1280x720 frames |"
        )
        print(
            f"| Lambda code locally (fake AWS clients) | {statistics.median(handler_runs) * 1000:.2f} ms "
            f"per event, module import {import_time * 1000:.0f} ms | Apple/Intel laptop, not AWS |"
        )
        return

    print(f"machine: {machine}")
    print(f"metrology only:          {fps_metrology:6.1f} FPS")
    print(f"metrology + ONNX model:  {fps_model:6.1f} FPS")
    print(f"FAIL frame (with encode): {fail_ms:5.1f} ms")
    print(
        f"calibration error:       mean {statistics.mean(errors):.3f} mm, "
        f"max {max(errors):.3f} mm over {len(errors)} measurements"
    )
    print(
        f"lambda handler locally:  median {statistics.median(handler_runs) * 1000:.2f} ms, "
        f"module import {import_time * 1000:.0f} ms (fake AWS clients, not an AWS cold start)"
    )


if __name__ == "__main__":
    main()
