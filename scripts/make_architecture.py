"""Write docs/architecture.excalidraw: editable Excalidraw source of the diagram.

The README shows docs/architecture.svg. This script writes the same boxes and
arrows as an Excalidraw scene so the diagram can be edited on excalidraw.com
(File - Open) and exported again.

Usage::

    python scripts/make_architecture.py --out docs/architecture.excalidraw
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BOXES = [
    {
        "x": 40,
        "y": 110,
        "w": 210,
        "h": 120,
        "bg": "#e7f5ff",
        "title": "OpenCV Edge Node",
        "lines": ["undistort - ArUco scale", "minAreaRect mm readout", "ONNX score + heat map"],
    },
    {
        "x": 300,
        "y": 110,
        "w": 210,
        "h": 120,
        "bg": "#e3fafc",
        "title": "Docker",
        "lines": ["python:3.10-slim multi-stage", "libgl1 + libglib2.0-0", "ENTRYPOINT edge pipeline"],
    },
    {
        "x": 560,
        "y": 110,
        "w": 210,
        "h": 120,
        "bg": "#fff4e6",
        "title": "AWS S3",
        "lines": ["defects/ prefix only", "JPEG + FAIL metadata", "30-day expiry lifecycle"],
    },
    {
        "x": 820,
        "y": 110,
        "w": 210,
        "h": 120,
        "bg": "#fff9db",
        "title": "AWS Lambda",
        "lines": ["S3 ObjectCreated trigger", "reads object metadata", "writes item + alert"],
    },
    {
        "x": 1080,
        "y": 110,
        "w": 230,
        "h": 120,
        "bg": "#ebfbee",
        "title": "DynamoDB",
        "lines": ["InspectionTelemetry", "PK part_id (S)", "SK timestamp (S)"],
    },
]

SIDE_BOXES = [
    {
        "x": 40,
        "y": 320,
        "w": 210,
        "h": 110,
        "bg": "#f8f9fa",
        "title": "PASS",
        "lines": ["green outline + mm readout", "stays on the device", "no network call"],
    },
    {
        "x": 300,
        "y": 320,
        "w": 210,
        "h": 110,
        "bg": "#fff5f5",
        "title": "FAIL",
        "lines": ["red outline + heat map", "FAIL only upload to S3", "cv2.imencode JPEG"],
    },
    {
        "x": 820,
        "y": 320,
        "w": 210,
        "h": 110,
        "bg": "#f3f0ff",
        "title": "SNS / Slack alert",
        "lines": ["SNS email (optional)", "Slack incoming webhook", "alert error never blocks"],
    },
]

rng = random.Random(20261222)
elements = []


def base(kind: str, x: float, y: float, w: float, h: float) -> dict:
    return {
        "id": f"{kind}-{rng.randrange(10**9):09d}",
        "type": kind,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "angle": 0,
        "strokeColor": "#343a40",
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "strokeStyle": "solid",
        "roughness": 1,
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "roundness": {"type": 3},
        "seed": rng.randrange(10**9),
        "version": 1,
        "versionNonce": rng.randrange(10**9),
        "isDeleted": False,
        "boundElements": [],
        "updated": 1,
        "link": None,
        "locked": False,
    }


def text(x: float, y: float, value: str, size: int = 14) -> dict:
    lines = value.split("\n")
    width = max(len(line) for line in lines) * size * 0.6
    height = len(lines) * size * 1.25
    el = base("text", x, y, width, height)
    el.update(
        {
            "strokeColor": "#212529",
            "text": value,
            "fontSize": size,
            "fontFamily": 1,
            "textAlign": "left",
            "verticalAlign": "top",
            "containerId": None,
            "originalText": value,
            "lineHeight": 1.25,
            "autoResize": True,
        }
    )
    el.pop("roundness", None)
    el.pop("boundElements", None)
    return el


def box(spec: dict) -> dict:
    rect = base("rectangle", spec["x"], spec["y"], spec["w"], spec["h"])
    rect["backgroundColor"] = spec["bg"]
    body = spec["title"] + "\n" + "\n".join(spec["lines"])
    label = text(spec["x"] + 12, spec["y"] + 14, body, 14)
    label["groupIds"] = [rect["id"]]
    rect["groupIds"] = [rect["id"]]
    elements.append(rect)
    elements.append(label)
    return rect


def arrow(start: dict, end: dict) -> None:
    x1, y1 = start["x"] + start["width"] / 2, start["y"] + start["height"] / 2
    x2, y2 = end["x"] + end["width"] / 2, end["y"] + end["height"] / 2
    el = base("arrow", x1, y1, x2 - x1, y2 - y1)
    el.update(
        {
            "points": [[0, 0], [x2 - x1, y2 - y1]],
            "lastCommittedPoint": None,
            "startBinding": {"elementId": start["id"], "focus": 0, "gap": 4},
            "endBinding": {"elementId": end["id"], "focus": 0, "gap": 4},
            "startArrowhead": None,
            "endArrowhead": "arrow",
        }
    )
    el.pop("roundness", None)
    start["boundElements"].append({"id": el["id"], "type": "arrow"})
    end["boundElements"].append({"id": el["id"], "type": "arrow"})
    elements.append(el)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the Excalidraw architecture diagram")
    parser.add_argument("--out", default=str(ROOT / "docs" / "architecture.excalidraw"))
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    elements.append(text(40, 24, "Visual Metrology Inspector - system architecture", 24))
    elements.append(
        text(
            40,
            68,
            "FAIL only upload: dimensional out-of-spec or surface anomaly above threshold. PASS stays local.",
            14,
        )
    )

    rects = [box(spec) for spec in BOXES]
    for left, right in zip(rects, rects[1:]):
        arrow(left, right)
    side_rects = [box(spec) for spec in SIDE_BOXES]
    arrow(rects[1], side_rects[1])  # Docker -> FAIL capture
    arrow(rects[3], side_rects[2])  # Lambda -> SNS / Slack alert

    # One element per line: small diff, and every line stays easy to read.
    rows = [json.dumps(el, separators=(",", ":")) for el in elements]
    # Build the final JSON directly: header, one element per line, footer.
    text_out = (
        '{"type":"excalidraw","version":2,'
        '"source":"https://github.com/Ishanrai131/visual-metrology-inspector",'
        '"elements":[' + ",\n".join(rows) + '],'
        '"appState":{"viewBackgroundColor":"#ffffff","gridSize":null},"files":{}}'
    )
    json.loads(text_out)  # fail early if the scene is not valid JSON
    out.write_text(text_out + "\n")
    print(f"wrote {out} ({len(elements)} elements)")


if __name__ == "__main__":
    main()
