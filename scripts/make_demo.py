"""Build docs/demo.gif: a short synthetic animation of the inspection pipeline.

No camera and no AWS account are needed. The script draws a bright part on a
dark frame, runs the real edge pipeline (undistort, minAreaRect metrology,
ONNX anomaly detector, heat map overlay, FAIL-only upload), then animates the
result: a scan line moves over the part, the annotated result fades in, and
the log lines appear in the terminal panel.

Scene 1: a good part passes (green outline, no upload).
Scene 2: an out-of-spec scratched part fails (red outline, heat map on the
scratch, upload log lines).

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
OUT_W, OUT_H = 440, 248  # annotated frame in the GIF
PANEL_H = 92  # terminal panel in the GIF
FPS = 10
SCAN_FRAMES = 12  # frames of the scan line sweep
REVEAL_FRAMES = 4  # frames of the fade from raw frame to annotation
LINE_FRAMES = 3  # frames between two new log lines
COLORS = 16
MAX_LINE = 60

LOG_LINES: List[str] = []


class _Collect(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        line = f"{record.name}: {record.getMessage()}"
        if len(line) > MAX_LINE:
            line = line[: MAX_LINE - 3] + "..."
        LOG_LINES.append(line)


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


def resize_top(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def compose(top: np.ndarray, lines: List[str]) -> np.ndarray:
    """Frame on top, terminal panel with the last log lines below."""
    panel = np.full((PANEL_H, OUT_W, 3), (24, 24, 24), np.uint8)
    cv2.line(panel, (0, 0), (OUT_W, 0), (70, 70, 70), 1)
    y = 21
    for line in lines[-4:]:
        green = "PASS" in line or "uploaded" in line or "PutObject" in line
        color = (150, 230, 150) if green else (200, 200, 200)
        if "FAIL" in line and "PASS" not in line:
            color = (120, 150, 250)
        cv2.putText(panel, line, (6, y), cv2.FONT_HERSHEY_PLAIN, 0.78, color, 1, cv2.LINE_AA)
        y += 17
    return np.vstack([top, panel])


def scan_frame(base: np.ndarray, frac: float) -> np.ndarray:
    """Raw frame with a bright scan line that moves from top to bottom."""
    img = base.copy()
    y = int(min(max(frac, 0.0), 1.0) * (OUT_H - 1))
    cv2.line(img, (0, y), (OUT_W, y), (255, 220, 0), 2)
    for d, color in ((3, (150, 130, 20)), (6, (90, 80, 20))):
        cv2.line(img, (0, max(0, y - d)), (OUT_W, max(0, y - d)), color, 1)
    return img


def animate_scene(
    raw: np.ndarray,
    annotated: np.ndarray,
    measure_line: str,
    final_lines: List[str],
    hold: int,
) -> List[np.ndarray]:
    """Scan sweep, fade to the annotation, then reveal the log lines one by one."""
    base = resize_top(raw)
    ann = resize_top(annotated)
    out: List[np.ndarray] = []

    for i in range(SCAN_FRAMES):
        frac = (i + 1) / SCAN_FRAMES
        status = f"edge.pipeline: scanning part ... {int(frac * 100)}%"
        out.append(compose(scan_frame(base, frac), [status]))

    for i in range(REVEAL_FRAMES):
        alpha = (i + 1) / REVEAL_FRAMES
        top = cv2.addWeighted(base, 1.0 - alpha, ann, alpha, 0)
        out.append(compose(top, [measure_line]))

    shown: List[str] = [measure_line]
    for line in final_lines:
        shown.append(line)
        for _ in range(LINE_FRAMES):
            out.append(compose(ann, shown))
    for _ in range(hold):
        out.append(compose(ann, shown))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the README demo GIF")
    parser.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("edge.calibration").setLevel(logging.WARNING)
    logging.getLogger().addHandler(_Collect())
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
            # (width_mm, height_mm, scratch, label, hold)
            (40.0, 30.0, False, "good part", 8),
            (43.0, 30.0, True, "out-of-spec part with scratch", 12),
        ]
        for width_mm, height_mm, scratch, label, hold in scenes:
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
                "%s: %s %.2f x %.2f mm type=%s score=%s",
                label,
                verdict,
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
            measure_line = (
                f"edge.metrology: {result.measurements_mm['width']:.2f} x "
                f"{result.measurements_mm['height']:.2f} mm, {verdict}"
            )
            frames.extend(animate_scene(raw, annotated, measure_line, list(LOG_LINES), hold))

    rgb = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    pal = [im.quantize(colors=COLORS, method=Image.Quantize.MEDIANCUT) for im in rgb]
    pal[0].save(
        out_path,
        save_all=True,
        append_images=pal[1:],
        duration=1000 // FPS,
        loop=0,
        optimize=True,
    )
    print(
        f"wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB, "
        f"{len(pal)} frames, {len(pal) / FPS:.1f} s)"
    )


if __name__ == "__main__":
    main()
