"""Build docs/demo.gif: a 10-second synthetic inspection run.

No camera and no AWS account are needed. The script draws a bright part on a
dark frame, runs the real edge pipeline (undistort, minAreaRect metrology,
ONNX anomaly detector, heat map overlay, FAIL-only upload) and records the
annotated frames with the log lines in a terminal panel.

What is real and what is a stub:

- real: src/edge/pipeline.py, src/edge/metrology.py, src/edge/anomaly_detector.py,
  src/cloud/aws_client.py (AwsCloudClient.upload_defect_image is called).
- stub: the ONNX "scratch detector" is built here with the onnx package
  (a dark line on the part gives a high anomaly map). It is not a trained
  defect model.
- stub: the S3 client only records the put_object call and logs it. No AWS
  call is made.

Usage::

    python scripts/make_demo.py --out docs/demo.gif
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cloud.aws_client import AwsCloudClient  # noqa: E402
from edge.anomaly_detector import DetectorConfig, OnnxAnomalyDetector  # noqa: E402
from edge.calibration import load_camera_model  # noqa: E402
from edge.pipeline import Inspector, load_thresholds  # noqa: E402

SCALE = 10.0  # pixels per mm
FRAME_W, FRAME_H = 1280, 720
PANEL_H = 120
OUT_W, OUT_H = 720, 405
FPS = 10

LOG_LINES: List[str] = []


class _Collect(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if len(text) > 70:
            text = text[:67] + "..."
        LOG_LINES.append(f"{record.name}: {text}")


def build_scratch_model(path: Path) -> None:
    """Write a small ONNX model that marks dark thin lines on a bright part.

    Input: [1, 3, 224, 224] RGB 0..1 (normalization: unit).
    Output: anomaly_map [1, 1, 55, 55]: ReLU(local_mean - pixel - 0.15),
    spread by a 5x5 average, scaled by 8 and masked to the part centre.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    size, out = 224, 55

    def const(name: str, array: np.ndarray):
        return helper.make_node(
            "Constant", [], [name], value=numpy_helper.from_array(array, name=name + "_v")
        )

    mask = np.zeros((1, 1, out, out), np.float32)
    lo, hi = int(out * 0.14), int(out * 0.86)
    mask[:, :, lo:hi, lo:hi] = 1.0

    nodes = [
        # Work on a 55x55 grid: cheap and enough to see a scratch.
        helper.make_node("ReduceMean", ["input"], ["gray"], axes=[1], keepdims=1),
        helper.make_node(
            "AveragePool", ["gray"], ["small"],
            kernel_shape=[8, 8], strides=[4, 4],
        ),
        helper.make_node(
            "AveragePool", ["small"], ["local_mean"],
            kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2], count_include_pad=1,
        ),
        helper.make_node("Sub", ["local_mean", "small"], ["diff"]),
        const("dead_zone", np.array([0.15], np.float32)),
        helper.make_node("Sub", ["diff", "dead_zone"], ["above"]),
        helper.make_node("Relu", ["above"], ["response"]),
        # Spread the scratch response so the heat map is a glow, not a hairline.
        helper.make_node(
            "AveragePool", ["response"], ["spread"],
            kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2], count_include_pad=1,
        ),
        const("gain", np.array([8.0], np.float32)),
        helper.make_node("Mul", ["spread", "gain"], ["boosted"]),
        const("centre_mask", mask),
        helper.make_node("Mul", ["boosted", "centre_mask"], ["anomaly_map"]),
    ]
    graph = helper.make_graph(
        nodes,
        "scratch_detector",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, out, out])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class StubS3:
    """Records put_object calls. Makes no network call."""

    def __init__(self) -> None:
        self.log = logging.getLogger("demo.s3")
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)
        meta = kwargs["Metadata"]
        self.log.info(
            "PutObject s3://%s/%s (%d bytes) metadata: measured_mm=%s defect_type=%s anomaly_score=%s",
            kwargs["Bucket"],
            kwargs["Key"],
            len(kwargs["Body"]),
            meta["measured_mm"],
            meta["defect_type"],
            meta["anomaly_score"] or "none",
        )
        return {"ETag": "stub"}


def draw_part(
    width_mm: float,
    height_mm: float,
    scratch: bool,
    size: Tuple[int, int] = (FRAME_H, FRAME_W),
) -> np.ndarray:
    """Dark table with one bright part in the centre. Optional dark scratch."""
    frame = np.full((size[0], size[1], 3), 38, np.uint8)
    w = int(round(width_mm * SCALE))
    h = int(round(height_mm * SCALE))
    cx, cy = size[1] // 2, size[0] // 2
    x0, y0 = cx - w // 2, cy - h // 2
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (190, 190, 190), thickness=-1)
    if scratch:
        cv2.line(
            frame,
            (x0 + int(w * 0.28), y0 + int(h * 0.68)),
            (x0 + int(w * 0.72), y0 + int(h * 0.32)),
            (60, 60, 60),
            thickness=16,
            lineType=cv2.LINE_AA,
        )
    return frame


def render_panel(annotated: np.ndarray, lines: List[str], elapsed: float = 0.0) -> np.ndarray:
    """Annotated frame (scaled) above a terminal panel with the last log lines."""
    small = cv2.resize(annotated, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    panel = np.full((PANEL_H, OUT_W, 3), (24, 24, 24), np.uint8)
    cv2.line(panel, (0, 0), (OUT_W, 0), (70, 70, 70), 1)
    # Recording timecode so the GIF reads as a live screen capture.
    cv2.circle(panel, (OUT_W - 122, 13), 5, (60, 60, 230), -1)
    cv2.putText(
        panel,
        f"REC  {int(elapsed // 60):02d}:{elapsed % 60:04.1f}",
        (OUT_W - 110, 18),
        cv2.FONT_HERSHEY_PLAIN,
        0.95,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    y = 40
    for line in lines[-6:]:
        color = (150, 230, 150) if "PASS" in line or "uploaded" in line or "PutObject" in line else (200, 200, 200)
        if "FAIL" in line and "PASS" not in line:
            color = (120, 150, 250)
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_PLAIN, 0.95, color, 1, cv2.LINE_AA)
        y += 22
    return np.vstack([small, panel])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the README demo GIF")
    parser.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("edge.calibration").setLevel(logging.WARNING)
    handler = _Collect()
    logging.getLogger().addHandler(handler)
    logger = logging.getLogger("demo.run")

    camera = load_camera_model(ROOT / "configs" / "camera_matrix.yaml")
    thresholds = load_thresholds(ROOT / "configs" / "thresholds.yaml")

    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "scratch.onnx"
        build_scratch_model(model_path)
        config = DetectorConfig(
            input_size=(224, 224),
            normalization="unit",
            score_threshold=float(thresholds["anomaly"]["score_threshold"]),
            score_scale=0.22,
            mask_threshold=float(thresholds["anomaly"]["mask_threshold"]),
        )
        detector = OnnxAnomalyDetector(model_path, config)
        s3 = StubS3()
        cloud = AwsCloudClient(
            bucket="metrology-defect-captures-demo",
            prefix="defects/",
            s3_client=s3,
        )
        inspector = Inspector(
            camera=camera,
            thresholds=thresholds,
            detector=detector,
            cloud=cloud,
            pixels_per_mm=SCALE,
            output_dir=None,
            part_id="bracket-07",
        )

        frames: List[np.ndarray] = []
        scenes = [
            # (width_mm, height_mm, scratch, label, frames)
            (40.0, 30.0, False, "good part", 50),
            (43.0, 30.0, True, "out-of-spec part with scratch", 50),
        ]
        for width_mm, height_mm, scratch, label, count in scenes:
            raw = draw_part(width_mm, height_mm, scratch)
            logging.disable(logging.INFO)
            for _ in range(3):  # fill caches before recording
                inspector.process_frame(raw)
            logging.disable(logging.NOTSET)
            LOG_LINES.clear()
            s3.calls.clear()
            result, annotated = inspector.process_frame(raw)
            verdict = "PASS" if result.passed else "FAIL"
            logger.info(
                "%s: %s %s %.2f x %.2f mm type=%s score=%s",
                label,
                verdict,
                result.inspection_id,
                result.measurements_mm["width"],
                result.measurements_mm["height"],
                result.defect_type,
                "n/a" if result.anomaly_score is None else f"{result.anomaly_score:.3f}",
            )
            print(
                f"{label}: {verdict} {result.measurements_mm['width']:.2f} x "
                f"{result.measurements_mm['height']:.2f} mm, type={result.defect_type}, "
                f"score={result.anomaly_score}, uploads={len(s3.calls)}"
            )
            lines = list(LOG_LINES)
            for i in range(count):
                # Show the log lines one at a time, then hold the full panel.
                shown = lines[: 1 + i // 7]
                frames.append(render_panel(annotated, shown, (len(frames)) / FPS))

    rgb = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in rgb]
    pal[0].save(
        out_path,
        save_all=True,
        append_images=pal[1:],
        duration=1000 // FPS,
        loop=0,
        optimize=True,
    )
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB, {len(pal)} frames)")


if __name__ == "__main__":
    main()
