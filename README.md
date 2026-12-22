# Visual Metrology Inspector

[![CI](https://github.com/Ishanrai131/visual-metrology-inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishanrai131/visual-metrology-inspector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Docker](https://img.shields.io/badge/docker-multi--stage-2496ed)
![License](https://img.shields.io/badge/license-MIT-green)

A cloud-connected machine vision system for dimensional metrology and surface
defect inspection.

The edge layer captures frames, removes lens distortion, scales pixels to
millimetres with an ArUco marker, measures the part to sub-pixel accuracy and
scores surface anomalies with an ONNX / PatchCore model. Parts that fail go to
the cloud: the annotated image lands in S3, and an AWS Lambda writes the
telemetry to DynamoDB and sends an SNS and/or Slack alert.

## Demo

![Inspection demo: a good part passes, an out-of-spec scratched part fails and uploads](docs/demo.gif)

*Short animation (about 7 seconds) of `src/edge/pipeline.py` on synthetic
frames. First a scan line moves over a 40 x 30 mm part. The green outline,
mm readout and `PASS` verdict fade in, and the terminal panel adds the
measurement line. Nothing is uploaded. Then the scan line moves over a 43 x
30 mm part with a scratch. The red outline, the heat map on the scratch and
the `FAIL` verdict appear, with the dimensional + surface reasons. The
terminal panel then adds the upload lines one by one: the annotated JPEG is
encoded with `cv2.imencode`, uploaded to S3 with metadata
`measured_mm=43.09x30.09`, `defect_type=dimensional+surface`,
`anomaly_score=0.816`, and the `PutObject` call is logged.*

The demo has no camera and no AWS account. The ONNX scratch detector is a
small synthetic model built by `scripts/make_demo.py`, and the S3 client is a
local stub that records the `put_object` call and logs it. The pipeline,
metrology, detector and cloud client code is the real code. The GIF is an
animation built from synthetic frames, not a camera recording. Rebuild it with
`python scripts/make_demo.py`.

## Architecture

![Architecture: OpenCV edge node, Docker, AWS S3, Lambda, DynamoDB](docs/architecture.svg)

Editable source: [`docs/architecture.excalidraw`](docs/architecture.excalidraw)
(open it on [excalidraw.com](https://excalidraw.com), File > Open). Rebuild it
with `python scripts/make_architecture.py`.

```
 Camera ──▶ OpenCV Edge Node (Docker: python:3.10-slim, OpenCV + ONNX Runtime)
              │  undistort ─▶ ArUco scale ─▶ minAreaRect mm ─▶ crop ─▶ anomaly score
              │
              ├─ PASS ─▶ green overlay, nothing leaves the device
              │
              └─ FAIL ─▶ annotated JPEG + heat map + metadata ─▶ S3 (defects/)
                                                                  │ ObjectCreated
                                                                  ▼
                                                       Lambda ─▶ DynamoDB InspectionTelemetry
                                                               └─▶ SNS / Slack alert
```

## Benchmarks

Measured with `python scripts/benchmark.py` on a 2015 Intel laptop, no GPU.
The frames are synthetic 1280x720 images (bright part on a dark table). All
values are from this run, not from a spec sheet.

| Metric | Result | Notes |
| --- | --- | --- |
| Edge FPS, metrology only (undistort + minAreaRect) | **22 FPS** | 1280x720, 1 CPU core class, Python 3.9, OpenCV 4.10 headless |
| Edge FPS, metrology + ONNX detector | **13 FPS** | Same frame, tiny 56x56 synthetic ONNX model; 93 ms per FAIL frame including JPEG encode |
| Calibration error (pixel-to-mm + outline) | **mean 0.088 mm, max 0.091 mm** | 30 synthetic sizes, 10 to 50 mm, 10 px/mm, Gaussian noise sigma = 3 |
| Lambda handler, local run with fake AWS clients | **0.28 ms per event**, module import 482 ms | This is not an AWS cold start. It shows only the handler work in Python. |
| AWS Lambda cold start | **not measured yet** | Needs a deployed stack. See below for how to measure it. |

**About the numbers**

- FPS is `frames / seconds` over 60 `Inspector.process_frame()` calls after 5
  warm-up frames. A real anomalib PatchCore or Padim model is larger than the
  demo model and will lower the detector FPS. Measure your own model with
  `scripts/benchmark.py` after you train it.
- Calibration error is the absolute error of `measure_part` on parts of known
  size with a fixed scale of 10 px/mm. A real camera adds the ArUco scale
  error and lens distortion residual.
- To measure the real AWS cold start, deploy
  `infrastructure/template.yaml`, then watch `Duration` and the `Init
  Duration` report in CloudWatch Logs for `visual-metrology-defect-handler`
  after an update, or run `scripts/deploy_aws.sh` and time the first FAIL
  upload. Add the result in the table above.

## Repository layout

```
visual-metrology-inspector/
├── .github/workflows/ci.yml       pytest (pixel-to-mm + full suite) and Docker build + smoke run
├── .dockerignore
├── configs/
│   ├── camera_matrix.yaml         camera intrinsics, distortion, ArUco reference
│   └── thresholds.yaml            dimensional tolerances (mm) and anomaly cut-offs
├── data/
│   ├── calibration_boards/        checkerboard images for camera calibration
│   └── sample_parts/              good and defective part images / videos
├── docs/
│   ├── demo.gif                   README demo animation (built by scripts/make_demo.py)
│   ├── architecture.svg           architecture diagram for the README
│   └── architecture.excalidraw    editable Excalidraw source of the diagram
├── src/
│   ├── edge/
│   │   ├── calibration.py         lens undistortion and ArUco pixel-to-mm scale
│   │   ├── metrology.py           sub-pixel edge and contour dimensioning
│   │   ├── anomaly_detector.py    ONNX / PatchCore defect inference
│   │   └── pipeline.py            main real-time inspection loop
│   └── cloud/
│       └── aws_client.py          boto3 S3 uploader and telemetry metadata
├── infrastructure/
│   ├── lambda_function.py         Lambda handler: DynamoDB record + SNS/Slack alert
│   ├── template.yaml              CloudFormation: bucket, table, Lambda, IAM, SNS
│   └── iam_policy.json            least-privilege edge policy (standalone JSON)
├── scripts/
│   ├── train_anomalib.py          anomalib training + ONNX export + calibration
│   ├── deploy_aws.sh              deploy the Phase 4 stack and Lambda code
│   ├── make_demo.py               build docs/demo.gif (synthetic, no AWS call)
│   ├── make_architecture.py       build docs/architecture.excalidraw
│   └── benchmark.py               FPS, calibration error and handler timing
├── notebooks/
│   └── colab_train_anomalib.ipynb Google Colab: train and download the model
├── tests/
│   ├── test_metrology.py          pixel-to-mm math, ArUco, dimensions
│   ├── test_anomaly_detector.py   ONNX score, heat map and mask
│   ├── test_pipeline.py           crop, heat map overlay, inspection loop, FAIL-only upload
│   ├── test_aws_client.py         S3 upload, metadata, FAIL-only rule
│   └── test_lambda.py             DynamoDB record, SNS and Slack alerts
├── Dockerfile                     multi-stage python:3.10-slim image
├── requirements.txt
└── README.md
```

## Quick start

Python 3.10+ is recommended (3.9 also works). OpenCV is the headless build, so
no display is needed.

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
Rebuild the demo and the benchmarks with:

```bash
pip install pillow onnx                # needed by the demo and benchmark scripts
python scripts/make_demo.py            # writes docs/demo.gif
python scripts/benchmark.py            # prints the numbers in the table above
python scripts/benchmark.py --markdown # same numbers as README table rows
```

## Docker

The `Dockerfile` is multi-stage:

1. `builder` (`python:3.10-slim`) creates `/opt/venv` and installs
   `requirements.txt`.
2. `runtime` (`python:3.10-slim`) installs `libgl1`, `libglib2.0-0` (OpenCV
   shared libraries) and `libgomp1` (ONNX Runtime), copies `/opt/venv`, the
   configs and the source, then runs as the unprivileged user `inspector`.
   Entrypoint: `python src/edge/pipeline.py`.

```bash
docker build -t visual-metrology-inspector .
docker run --rm visual-metrology-inspector --help
docker run --rm -v "$PWD/reports:/app/reports" -v "$PWD/data:/app/data" \
    visual-metrology-inspector --source /app/data/sample_parts/part.mp4 --no-display
```

To enable cloud reporting, pass the environment variables and credentials:

```bash
docker run --rm -v "$PWD/reports:/app/reports" -v "$PWD/models:/app/models" \
    -e AWS_S3_BUCKET=metrology-defect-captures-yourname -e AWS_REGION=eu-west-1 \
    -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
    visual-metrology-inspector --source 0 --model /app/models/anomaly.onnx --no-display
```

The image has `PYTHONPATH=/app/src`, so `from edge...` imports work with the
direct script entrypoint.

## Phase 2: camera calibration and spatial scale

### 1. Camera calibration (`src/edge/calibration.py`)

1. Write the printable targets:

   ```bash
   python -m edge.calibration targets
   ```

   This writes `data/targets/checkerboard_9x6_25mm.png` (9x6 inner corners,
   25 mm squares) and `data/targets/aruco_dict_4x4_50_0_50mm.png` (50 mm
   marker). Print both at 100% scale, not fit-to-page. Check the square size
   with a ruler.

2. Take 15 to 20 photos of the checkerboard from different angles and
   distances. Put them in `data/calibration_boards/`.

3. Run the calibration:

   ```bash
   python -m edge.calibration calibrate
   ```

   The command runs `cv2.findChessboardCorners`, `cv2.cornerSubPix` and
   `cv2.calibrateCamera`, then writes `configs/camera_matrix.yaml` with
   `image_size`, `camera_matrix`, `dist_coeffs` and the ArUco settings. Use
   `--pattern-cols`, `--pattern-rows`, `--square-mm` if your board differs.

   Check the printed RMS reprojection error. Below 1 px is good.

`load_camera_model()` reads the saved file. `undistort()` removes radial and
tangential distortion and crops the black border, so one pixel has the same
physical size everywhere in the image.

### 2. Dynamic scale from an ArUco marker

Place the printed marker (DICT_4X4_50, ID 0, side 50.0 mm, perimeter 200.0 mm)
flat on the inspection surface next to the part. `measure_scale()` detects it
with `cv2.aruco.ArucoDetector` and uses the marker perimeter:

```
pixels_per_mm = marker_perimeter_px / (4 * marker_size_mm)
```

For the 50 mm marker the real perimeter is 200 mm. The scale refreshes every
`--calibration-interval` frames (default 30), so a change in camera height is
corrected without touching the config. Check the scale of one photo:

```bash
python -m edge.calibration scale --image data/sample_parts/part_with_marker.jpg
```

Pass `--pixels-per-mm` to use a fixed scale instead.

### 3. Sub-pixel metrology (`src/edge/metrology.py`)

- Gaussian blur and `cv2.Canny` edges on the grey image, then a morphological
  close (`cv2.morphologyEx`) to connect the edges of each boundary.
- The largest closed `cv2.findContours` outline is the part.
- `cv2.minAreaRect` fits the minimum-area bounding box to the outline; its
  four corners are refined with `cv2.cornerSubPix`.
- Width (long axis), height, area and angle are computed from the refined
  corners and divided by `pixels_per_mm`.

`check_tolerances()` flags a Dimensional Fail when a measurement is outside
`target_mm +/- tolerance_mm` from `configs/thresholds.yaml`:

```yaml
features:
  width:  {target_mm: 40.0, tolerance_mm: 0.5}
  height: {target_mm: 30.0, tolerance_mm: 0.5}
```

## Phase 3: surface anomaly detection

### Train and export the model (`scripts/train_anomalib.py`)

Training uses Intel anomalib (Padim or Patchcore, one epoch, about 5 minutes
on a free Colab GPU). It does not need labelled defects: only photos of a good
part.

On Google Colab, open `notebooks/colab_train_anomalib.ipynb` and run all
cells. Locally or on any GPU machine (`pip install -e ".[train]"`):

```bash
# MVTec AD category (downloaded by anomalib): screw, metal_nut, transistor, ...
python scripts/train_anomalib.py --datamodule mvtec --category screw --model padim

# your own part: data/parts/bracket/good/*.jpg (30-40 photos) and optional bad/*.jpg
python scripts/train_anomalib.py --datamodule folder \
    --data-dir data/parts/bracket --category bracket --model patchcore
```

Outputs in `models/`:

- `anomaly.onnx` - the ONNX model for onnxruntime.
- `anomaly_config.yaml` - input size, normalisation, `score_scale`, thresholds.

The script then scores the good and bad images with onnxruntime, picks the raw
threshold (Youden's J with defect photos; mean + 3*std of good scores without
them) and writes `score_scale = 2 * raw_threshold`. That maps the raw score to
a 0.0-1.0 score where 0.5 is the calibrated threshold.

### Detection (`src/edge/anomaly_detector.py`)

- `OnnxAnomalyDetector` loads `anomaly.onnx` and `anomaly_config.yaml` (same
  folder; `--model-config` overrides). The anomalib ONNX graph contains the
  resize and ImageNet normalisation, so the config uses `normalization: unit`:
  the edge passes RGB in 0..1 only. A model with a different input format can
  use `normalization: imagenet` or `raw`.
- On each frame the pipeline crops the part with the bounding box from
  Phase 2 (`edge.metrology.crop_part`, margin `inspection.part_margin`) and
  passes the crop to `score()`.
- `score()` returns an `AnomalyResult`: a 0.0-1.0 score, the defect flag, a
  0.0-1.0 heat map the size of the crop and a boolean defect mask (heat map at
  or above `anomaly.mask_threshold`). A raw score outside 0..1 needs
  `score_scale`; otherwise it is squashed and a warning is logged.
- `PatchCoreDetector` (memory-bank PatchCore with torch) remains as an
  optional alternative.

### Heat map overlay and verdict (`src/edge/pipeline.py`)

`overlay_heatmap()` maps the heat map to colours (`cv2.COLORMAP_JET`) and
blends it into the frame region with `cv2.addWeighted` (strength
`inspection.heatmap_alpha`). Only pixels above a small weight are blended, so
clean pixels keep their value. The part outline, dimensions, anomaly score and
the PASS/FAIL verdict are drawn on top.

## Phase 4: event-driven AWS telemetry

Only FAIL frames leave the edge (a dimensional out-of-spec result, a surface
anomaly above the threshold, or both). PASS frames are never uploaded.

### AWS resources (`infrastructure/template.yaml`)

| Resource | Setting |
| --- | --- |
| S3 bucket `metrology-defect-captures-<your-name>` | private, AES256, lifecycle rule expires `defects/` after 30 days, `ObjectCreated:*` notification |
| DynamoDB `InspectionTelemetry` | on-demand; partition key `part_id` (S), sort key `timestamp` (S) |
| Lambda `visual-metrology-defect-handler` | Python 3.12, writes one record per capture, sends alerts |
| SNS topic `visual-metrology-defect-alerts` | email subscription when `ALERT_EMAIL` is set |
| IAM role `visual-metrology-lambda-role` | `s3:GetObject` on `defects/*`, `dynamodb:PutItem` on the table, `sns:Publish` on the topic, own logs |
| IAM user `visual-metrology-edge` | `s3:PutObject` on `defects/*` and `dynamodb:PutItem` on the table only |

Deploy (needs AWS CLI v2 with admin credentials):

```bash
chmod +x scripts/deploy_aws.sh
BUCKET_NAME=metrology-defect-captures-yourname \
ALERT_EMAIL=you@example.com \
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/... \
./scripts/deploy_aws.sh
```

The script builds `build/lambda.zip`, deploys the CloudFormation stack,
uploads `infrastructure/lambda_function.py` with `update-function-code`, and
prints the outputs. `infrastructure/iam_policy.json` is the same edge policy
as standalone JSON, for a user or role created by hand.

Edge environment variables:

| Variable | Meaning |
| --- | --- |
| `AWS_S3_BUCKET` | bucket name; cloud reporting is off when unset |
| `AWS_REGION` | AWS region |
| `AWS_DEFECT_PREFIX` | key prefix, default `defects/` |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | access key of `visual-metrology-edge`, or use `~/.aws/credentials` |

No AWS credentials are stored in this repository.

### Edge upload (`src/cloud/aws_client.py`)

On a FAIL frame the pipeline encodes the annotated frame (red outline, mm
measurements, heat map, verdict) in memory with `cv2.imencode(".jpg", frame)`
and calls `AwsCloudClient.upload_defect_image()`. The object goes to
`defects/<YYYY>/<MM>/<DD>/<part_id>/<inspection_id>.jpg` with the telemetry as
S3 object metadata:

| Metadata key | Example |
| --- | --- |
| `measured_mm` | `43.09x30.09` (width x height in mm) |
| `defect_type` | `dimensional`, `surface`, `dimensional+surface` or `none` |
| `anomaly_score` | `0.8165`, or empty when no anomaly model ran |
| `part_id`, `timestamp`, `inspection_id`, `status` | `bracket-07`, ISO-8601 UTC, id, `FAIL` |
| `width_mm`, `height_mm`, `area_mm2`, `pixels_per_mm`, `reasons` | full numbers and the failure reasons |

A non-FAIL status is rejected by the client. A failed upload is logged and
never stops the live loop.

### Serverless processing (`infrastructure/lambda_function.py`)

The S3 `ObjectCreated:*` trigger (prefix `defects/`) invokes the Lambda. For
each capture it:

1. reads the object metadata (`head_object`),
2. writes one DynamoDB item keyed by `part_id` + `timestamp` with
   `inspection_id`, `status`, `defect_type`, `measured_mm`, `anomaly_score`,
   `measurements_mm` `{width, height, area}`, `pixels_per_mm`, `reasons`,
   `image_bucket`, `image_key`, `image_bytes`, `recorded_at`,
3. sends an alert with the part, measured mm, score, reasons and S3 path:
   SNS when `SNS_TOPIC_ARN` is set, Slack incoming webhook when
   `SLACK_WEBHOOK_URL` is set (both when both are set).

An alert failure is logged and does not block the DynamoDB record. Other keys
and non-image files are skipped.

## Tests and CI

```bash
pytest -q
```

- `tests/test_metrology.py`: pixel-to-millimetre conversions, perimeter-based
  ArUco scale, printable targets, camera model save/load, measurement of
  synthetic parts and tolerance checks.
- `tests/test_anomaly_detector.py`: a constant-output ONNX graph checks the
  0..1 score, the heat map and the mask.
- `tests/test_pipeline.py`: part crop, `cv2.addWeighted` heat map overlay and
  the inspection loop, including FAIL-only upload and defect types.
- `tests/test_aws_client.py`: S3 upload call, metadata keys, non-FAIL rejection.
- `tests/test_lambda.py`: DynamoDB record (part_id + timestamp), SNS publish,
  Slack webhook, skip rules with fake AWS clients.

`.github/workflows/ci.yml` runs on every push to `main` and every pull
request, on Python 3.10:

1. `pytest -q tests/test_metrology.py` - the pixel-to-mm conversion tests.
2. `pytest -q` - the full suite (it also installs `onnx` for the detector
   tests).
3. `docker build -t visual-metrology-inspector:ci .` then
   `docker run --rm visual-metrology-inspector:ci --help` - the image must
   build and the entrypoint must start.

The Docker build was not run on the author's machine (no Docker daemon
there). The Docker step runs in GitHub Actions on every push.

## Roadmap

- [x] Phase 1: repository structure, edge core, cloud client, CI and Docker
- [x] Phase 2: camera calibration CLI, ArUco perimeter scale, minAreaRect metrology
- [x] Phase 3: anomalib training/ONNX export script, crop inference, heat map overlay
- [x] Phase 4: CloudFormation backend, FAIL-only upload with metadata, Lambda to DynamoDB + SNS/Slack
- [x] Phase 5: multi-stage Dockerfile, CI with pixel-to-mm tests and Docker smoke run, demo GIF, architecture diagram, benchmarks
- [ ] Real trained anomaly model checked in (needs dataset or part photos)
- [ ] End-to-end cloud demo with real AWS resources (deploy the stack, run a FAIL capture)
- [ ] Measure AWS Lambda cold start on the deployed stack and add it to the benchmark table
- [ ] Camera calibration sample data
