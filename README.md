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
              │  undistort ─▶ ArUco scale ─▶ sub-pixel metrology ─▶ crop ─▶ anomaly score
              │
              ├─ PASS ─▶ green overlay, nothing leaves the device
              │
              └─ FAIL ─▶ annotated JPEG + heat map + telemetry ─▶ S3 (defects/)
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
│   └── thresholds.yaml            dimensional tolerances (mm) and anomaly cut-offs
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
├── scripts/train_anomalib.py      anomalib training + ONNX export + calibration
├── notebooks/
│   └── colab_train_anomalib.ipynb Google Colab: train and download the model
├── tests/
│   ├── test_metrology.py          pixel-to-mm math, ArUco, dimensions
│   ├── test_anomaly_detector.py   ONNX score, heat map and mask
│   └── test_pipeline.py           crop, heat map overlay, inspection loop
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

`Inspector.process_frame()` decides PASS or FAIL. On FAIL the annotated JPEG
is saved to `reports/defects/` and uploaded to S3 (if `AWS_S3_BUCKET` is set).
A failed network upload is logged and never stops the live loop.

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

`tests/test_metrology.py` covers the pixel-to-millimetre conversions, the
perimeter-based ArUco scale, the printable targets, saving and loading the
camera model, rectangle measurement on synthetic images (including a rotated
part) and the tolerance checks. `tests/test_anomaly_detector.py` runs a small
constant-output ONNX graph through `OnnxAnomalyDetector` to check the 0..1
score, the heat map and the mask. `tests/test_pipeline.py` checks the part
crop, the `cv2.addWeighted` heat map overlay and the full inspection loop with
a fake detector. CI also installs `onnx` for these tests.

`.github/workflows/ci.yml` runs pytest on Python 3.11 and then checks that the
Dockerfile builds, on every push to `main` and every pull request.

## Roadmap

- [x] Phase 1: repository structure, edge core, cloud client, CI and Docker
- [x] Phase 2: camera calibration CLI, ArUco perimeter scale, minAreaRect metrology
- [x] Phase 3: anomalib training/ONNX export script, crop inference, heat map overlay
- [ ] Real trained anomaly model checked in (needs dataset or part photos)
- [ ] End-to-end cloud demo with real AWS resources
- [ ] Camera calibration sample data
