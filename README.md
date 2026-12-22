# Visual Metrology Inspector

A cloud-connected machine vision system for dimensional metrology and surface
defect inspection.

The edge layer captures frames, removes lens distortion, scales pixels to
millimetres with an ArUco marker, measures the part to sub-pixel accuracy and
scores surface anomalies with an ONNX / PatchCore model. Parts that fail go to
the cloud: the annotated image lands in S3, and an AWS Lambda writes the
telemetry to DynamoDB and fires an SNS alert.

```
 Camera ──▶ Edge (Docker: OpenCV + ONNX Runtime)
              │  undistort ─▶ ArUco scale ─▶ sub-pixel metrology ─▶ anomaly score
              │
              ├─ PASS ─▶ green overlay, nothing leaves the device
              │
              └─ FAIL ─▶ annotated JPEG + telemetry metadata ─▶ S3 (defects/)
                                                               │ ObjectCreated
                                                               ▼
                                                    Lambda ─▶ DynamoDB telemetry
                                                           └─▶ SNS alert
```

## Repository layout

```
visual-metrology-inspector/
├── .github/workflows/ci.yml       pytest + Docker build on every push
├── configs/
│   ├── camera_matrix.yaml         camera intrinsics, distortion, ArUco reference
│   └── thresholds.yaml            dimensional tolerances (mm) and anomaly cut-off
├── data/
│   ├── calibration_boards/        checkerboard images for camera calibration
│   └── sample_parts/              good and defective part images / videos
├── src/
│   ├── edge/
│   │   ├── calibration.py         lens undistortion and ArUco pixel-to-mm scale
│   │   ├── metrology.py           sub-pixel edge and contour dimensioning
│   │   ├── anomaly_detector.py    ONNX / PatchCore defect inference
│   │   └── pipeline.py            main real-time inspection loop
│   └── cloud/
│       └── aws_client.py          boto3 S3 uploader and telemetry metadata
├── infrastructure/
│   ├── lambda_function.py         Lambda handler triggered by an S3 upload
│   └── iam_policy.json            least-privilege IAM permissions
├── tests/test_metrology.py        unit tests for the pixel-to-mm math
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quick start

Python 3.9+ is required. OpenCV is the headless build, so no display is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # optional: installs the edge and cloud packages
pytest -q
```

Run the inspector on a camera (index `0`), a video file or one image:

```bash
python -m edge.pipeline --source 0 --model models/anomaly.onnx
python -m edge.pipeline --source data/sample_parts/good_part.mp4 --no-display
python -m edge.pipeline --source data/sample_parts/defective_part.jpg \
    --model models/anomaly.onnx --pixels-per-mm 10.0 --no-display --no-cloud
```

`PYTHONPATH=src` is set by the editable install (or by the Docker image).

## How a frame is processed

### 1. Lens undistortion (`src/edge/calibration.py`)

`load_camera_model()` reads `configs/camera_matrix.yaml`. `undistort()` removes
radial and tangential distortion and crops the black border, so one pixel has
the same physical size everywhere in the image.

The file ships with placeholder intrinsics for a 1280x720 camera. Replace them
with your own calibration from a checkerboard:

```python
from pathlib import Path
from edge.calibration import calibrate_from_checkerboard

paths = sorted(Path("data/calibration_boards").glob("*.jpg"))
rms, camera_matrix, dist_coeffs = calibrate_from_checkerboard(
    paths, pattern_size=(9, 6), square_size_mm=25.0
)
print("RMS reprojection error (px):", rms)
print(camera_matrix.tolist())
print(dist_coeffs.ravel().tolist())
```

### 2. Pixel-to-millimetre scale (ArUco)

Print an ArUco marker (default `DICT_4X4_50`, ID 0) of a known side length and
fix it in the same plane as the part. `measure_scale()` detects the marker and
returns `pixels_per_mm = marker_side_px / marker_size_mm`. The pipeline
refreshes the scale every `--calibration-interval` frames (default 30). Pass
`--pixels-per-mm` to use a fixed scale.

### 3. Sub-pixel metrology (`src/edge/metrology.py`)

- Canny edges on the smoothed grey image, closed with a small morphology
  kernel.
- The largest closed contour is the part outline; it is reduced to a convex
  quadrilateral.
- `cv2.cornerSubPix` refines each corner to sub-pixel accuracy.
- Width (long axis), height, area and angle are computed from the refined
  corners and scaled to millimetres.

`check_tolerances()` compares each measured feature with `configs/thresholds.yaml`:

```yaml
features:
  width:  {nominal: 40.0, tolerance: 0.5}
  height: {nominal: 30.0, tolerance: 0.5}
```

### 4. Surface anomaly detection (`src/edge/anomaly_detector.py`)

- `OnnxAnomalyDetector` runs a model exported from PyTorch through ONNX
  Runtime. Input is resized to `DetectorConfig.input_size`, normalised with
  ImageNet mean/std and passed as NCHW float32. The first output scalar is
  read as a probability in `[0, 1]`; a value outside that range is treated as
  a logit. CPU, CoreML or CUDA execution providers are selected automatically.
- `PatchCoreDetector` scores patches against a memory bank of good-part
  embeddings (`.npz` with `embeddings` of shape `(N, 256)` and optional
  `image_size`). It needs the optional `torch` and `torchvision` packages
  (`pip install -e ".[patchcore]"`).

`configs/thresholds.yaml` sets `anomaly.score_threshold`.

### 5. Inspection loop (`src/edge/pipeline.py`)

`Inspector.process_frame()` runs steps 1 to 4, decides PASS or FAIL, draws the
outline, dimensions and verdict, and on FAIL saves the annotated JPEG to
`reports/defects/` and uploads it to S3 (if `AWS_S3_BUCKET` is set). A failed
network upload is logged and never stops the live loop.

## Cloud reporting

### Edge side (`src/cloud/aws_client.py`)

Environment variables:

| Variable | Meaning |
| --- | --- |
| `AWS_S3_BUCKET` | target bucket (required to enable cloud reporting) |
| `AWS_REGION` | AWS region |
| `AWS_DEFECT_PREFIX` | key prefix, default `defects/` |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | or use `~/.aws/credentials` / an instance role |

`AwsCloudClient.upload_defect_image()` puts the JPEG at
`<prefix>/<YYYY>/<MM>/<DD>/<part_id>/<inspection_id>.jpg`. The telemetry
(width, height, area, anomaly score, reasons, scale) is attached as S3 object
metadata, so the upload stays one atomic request.

### Cloud side (`infrastructure/lambda_function.py`)

The Lambda runs on an S3 `ObjectCreated` notification filtered to `defects/`.
It reads the object metadata, writes one item to DynamoDB (partition key
`inspection_id`) and publishes a JSON alert to SNS.

Setup outline:

1. Create a bucket, for example `my-defect-reports`.
2. Create a DynamoDB table `defect-inspections`, partition key `inspection_id` (string).
3. Create an SNS topic `defect-alerts` and subscribe your email or chat hook.
4. Deploy the Lambda (Python 3.11, handler `lambda_function.handler`) with
   environment variables `TABLE_NAME=defect-inspections` and
   `SNS_TOPIC_ARN=<topic arn>`.
5. Attach `infrastructure/iam_policy.json` after you replace
   `YOUR_BUCKET_NAME`, `YOUR_REGION`, `YOUR_ACCOUNT_ID`, `YOUR_TABLE_NAME`,
   `YOUR_TOPIC_NAME` and `YOUR_FUNCTION_NAME`. The policy only allows: put and
   read under `defects/`, put to the one table, publish to the one topic, and
   write the function's own logs.
6. Add an S3 event notification: all `ObjectCreated` events, prefix `defects/`,
   target the Lambda.

No AWS credentials are stored in this repository.

## Docker

The image runs the same on a laptop, a Raspberry Pi (linux/arm64) or an EC2
instance:

```bash
docker build -t visual-metrology-inspector .
docker run --rm -v "$PWD/reports:/app/reports" visual-metrology-inspector \
    --source data/sample_parts/part.mp4 --no-display
```

To enable cloud reporting, pass the environment variables and credentials:

```bash
docker run --rm -v "$PWD/reports:/app/reports" \
    -e AWS_S3_BUCKET=my-defect-reports -e AWS_REGION=eu-west-1 \
    -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
    visual-metrology-inspector --source 0 --no-display
```

## Tests and CI

```bash
pytest -q
```

`tests/test_metrology.py` covers the pixel-to-millimetre conversions,
the ArUco scale measurement, rectangle measurement on synthetic images
(including a rotated part) and the tolerance checks.

`.github/workflows/ci.yml` runs pytest on Python 3.11 and then checks that the
Dockerfile builds, on every push to `main` and every pull request.

## Roadmap

- [x] Phase 1: repository structure, edge core, cloud client, CI and Docker
- [ ] Training and export of the anomaly model (ONNX)
- [ ] End-to-end cloud demo with real AWS resources
- [ ] Camera calibration sample data
