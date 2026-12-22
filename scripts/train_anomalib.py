"""Train Padim or Patchcore with Intel anomalib and export to ONNX.

Run this on a machine with a GPU or on Google Colab (about 5 minutes for a
MVTec AD category). The edge device only needs ONNX Runtime.

Requirements:

    pip install "anomalib>=2.0" onnx onnxruntime onnxscript

Two data options:

1. MVTec AD category (downloaded by anomalib):
       python scripts/train_anomalib.py --datamodule mvtec --category screw --model padim

2. Your own photos of good parts (30-40 are enough), with an optional folder
   of defective photos:
       data/parts/bracket/good/*.jpg
       data/parts/bracket/bad/*.jpg
       python scripts/train_anomalib.py --datamodule folder \\
           --data-dir data/parts/bracket --category bracket --model patchcore

Outputs (in --output-dir, default models/):

    anomaly.onnx         ONNX model for onnxruntime (input: RGB, 0..1, NCHW)
    anomaly_config.yaml  input size, normalisation, score_scale, mask threshold

The anomalib ONNX graph already contains the resize and ImageNet normalisation
(after the pre-processor), so the config sets ``normalization: unit`` and the
edge passes RGB in 0..1 only.

After export the script scores good and defective images with onnxruntime,
picks the raw threshold (Youden's J, or mean + 3*std of good scores when there
are no defective photos) and writes ``score_scale = 2 * raw_threshold``. The
edge then reports a normalised 0..1 score where 0.5 is that threshold.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

logger = logging.getLogger("train_anomalib")

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
NORMAL_DIRS = ("good", "normal", "ok", "train/good")
ABNORMAL_DIRS = ("bad", "defect", "defective", "anomaly")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train anomalib Padim/Patchcore and export a calibrated ONNX model"
    )
    parser.add_argument("--datamodule", choices=("mvtec", "folder"), default="mvtec")
    parser.add_argument("--category", default="screw", help="MVTec category or a name for your part")
    parser.add_argument("--data-dir", default=None, help="dataset root (folder mode) or MVTec root")
    parser.add_argument("--model", choices=("padim", "patchcore"), default="padim")
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--layers", nargs="+", default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--coreset-ratio", type=float, default=0.1, help="Patchcore coreset ratio")
    parser.add_argument("--num-neighbors", type=int, default=9, help="Patchcore neighbours")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--calibration-limit", type=int, default=40)
    parser.add_argument("--skip-calibration", action="store_true")
    return parser


def _import_anomalib():
    try:
        from anomalib.data import Folder, MVTecAD
        from anomalib.deploy import ExportType
        from anomalib.engine import Engine
        from anomalib.models import Padim, Patchcore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "anomalib is not installed. Run: pip install 'anomalib>=2.0' onnx onnxruntime onnxscript"
        ) from exc
    return Folder, MVTecAD, ExportType, Engine, Padim, Patchcore


def _images(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _first_dir(root: Path, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if (root / name).is_dir() and _images(root / name):
            return name
    return None


def folder_layout(root: Path) -> Tuple[Optional[str], Optional[str]]:
    """Return (normal_dir, abnormal_dir) relative names inside a custom root."""
    return _first_dir(root, NORMAL_DIRS), _first_dir(root, ABNORMAL_DIRS)


def build_datamodule(args):
    Folder, MVTecAD, _, _, _, _ = _import_anomalib()
    size = (args.image_size, args.image_size)
    common = dict(
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        image_size=size,
    )
    if args.datamodule == "mvtec":
        root = args.data_dir or "./datasets/MVTecAD"
        return MVTecAD(root=root, category=args.category, **common)

    if not args.data_dir:
        raise SystemExit("--data-dir is required with --datamodule folder")
    root = Path(args.data_dir)
    normal_dir, abnormal_dir = folder_layout(root)
    if normal_dir is None:
        raise SystemExit(
            f"{root}: put 30-40 photos of a good part in a 'good/' folder (also tried {NORMAL_DIRS[1:]})"
        )
    placeholder_bad = False
    if abnormal_dir is None:
        # anomalib Folder needs an abnormal folder. Copy one good photo there
        # only to satisfy the datamodule; its label is a placeholder and the
        # threshold calibration ignores it.
        abnormal_dir = "bad"
        (root / abnormal_dir).mkdir(exist_ok=True)
        first = _images(root / normal_dir)[0]
        shutil.copyfile(first, root / abnormal_dir / first.name)
        placeholder_bad = True
        logger.warning(
            "no defective photos found: created %s with a copy of one good photo. "
            "Add real defects in %s/bad/ for a calibrated threshold",
            root / abnormal_dir,
            root,
        )
    datamodule = Folder(
        name=args.category,
        root=root,
        normal_dir=normal_dir,
        abnormal_dir=abnormal_dir,
        **common,
    )
    datamodule.placeholder_bad = placeholder_bad  # type: ignore[attr-defined]
    return datamodule


def build_model(args):
    _, _, _, _, Padim, Patchcore = _import_anomalib()
    if args.model == "padim":
        layers = args.layers or ["layer1", "layer2", "layer3"]
        return Padim(backbone=args.backbone, layers=layers, pre_trained=True)
    layers = args.layers or ["layer2", "layer3"]
    return Patchcore(
        backbone=args.backbone,
        layers=layers,
        pre_trained=True,
        coreset_sampling_ratio=args.coreset_ratio,
        num_neighbors=args.num_neighbors,
    )


def find_exported_onnx(export_path: Optional[Path], output_dir: Path) -> Path:
    """Locate the .onnx file that anomalib wrote."""
    candidates: List[Path] = []
    if export_path is not None:
        export_path = Path(export_path)
        if export_path.is_file() and export_path.suffix == ".onnx":
            candidates = [export_path]
        elif export_path.is_dir():
            candidates = sorted(export_path.rglob("*.onnx"))
    if not candidates:
        candidates = sorted(output_dir.rglob("*.onnx"))
    if not candidates:
        raise SystemExit("ONNX export not found; check the anomalib export output above")
    # Prefer the newest file with "model" in its name.
    candidates.sort(key=lambda p: (p.name != "model.onnx", p.stat().st_mtime))
    return candidates[-1] if candidates[0].name != "model.onnx" else candidates[0]


# --- calibration with onnxruntime -------------------------------------------


def _tensor(image_path: Path, input_size: int) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {image_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    array = resized.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(array, (2, 0, 1))[None, ...])


def raw_score(session, input_name: str, input_tensor: np.ndarray) -> float:
    """Raw score from an anomalib ONNX model: pred_score, else max of anomaly_map."""
    values = session.run(None, {input_name: input_tensor})
    names = [output.name for output in session.get_outputs()]
    score: Optional[float] = None
    map_max: Optional[float] = None
    for name, value in zip(names, values):
        array = np.asarray(value)
        lower = name.lower()
        if array.dtype == np.bool_ or "label" in lower or "mask" in lower:
            continue
        if array.size == 1 and ("score" in lower or "logit" in lower):
            score = float(array.reshape(-1)[0])
        elif array.ndim >= 2 and array.size > 1 and "map" in lower:
            map_max = float(np.asarray(array, dtype=np.float32).max())
    if score is None:
        score = map_max
    if score is None:
        score = float(np.asarray(values[0], dtype=np.float32).reshape(-1)[0])
    return score


def choose_threshold(good: Sequence[float], bad: Sequence[float]) -> float:
    """Pick the raw threshold: Youden's J with defect photos, mean + 3*std without."""
    good_arr = np.asarray(good, dtype=np.float64)
    if len(good_arr) == 0:
        raise ValueError("need at least one good score")
    if len(bad) == 0:
        if len(good_arr) < 2:
            return float(good_arr[0] * 1.05 + 1e-6)
        mean = float(good_arr.mean())
        std = float(good_arr.std(ddof=1))
        return mean + 3.0 * std if std > 0 else mean * 1.05 + 1e-6

    bad_arr = np.asarray(bad, dtype=np.float64)
    values = sorted(set(good_arr.tolist()) | set(bad_arr.tolist()))
    edges = [values[0] - 1e-6]
    edges += [(a + b) / 2.0 for a, b in zip(values, values[1:])]
    edges.append(values[-1] + 1e-6)

    best_threshold, best_j = edges[0], -2.0
    for threshold in edges:
        tpr = float((bad_arr >= threshold).mean())
        fpr = float((good_arr >= threshold).mean())
        j = tpr - fpr
        if j > best_j:
            best_j, best_threshold = j, threshold
    if best_j <= 0:
        logger.warning("good and bad scores overlap; the threshold may not separate them")
    return float(best_threshold)


def auroc(good: Sequence[float], bad: Sequence[float]) -> float:
    """Rank-based area under the ROC curve (Mann-Whitney U)."""
    if not good or not bad:
        return float("nan")
    g = np.asarray(good, dtype=np.float64)[:, None]
    b = np.asarray(bad, dtype=np.float64)[None, :]
    wins = float((b > g).sum()) + 0.5 * float((b == g).sum())
    return wins / (len(good) * len(bad))


def calibration_images(args, placeholder_bad: bool) -> Tuple[List[Path], List[Path]]:
    limit = max(1, int(args.calibration_limit))
    if args.datamodule == "mvtec":
        root = Path(args.data_dir or "./datasets/MVTecAD") / args.category / "test"
        good = _images(root / "good")[:limit]
        bad: List[Path] = []
        if root.is_dir() and not placeholder_bad:
            for child in sorted(root.iterdir()):
                if child.is_dir() and child.name != "good":
                    bad.extend(_images(child))
        return good, bad[:limit]

    root = Path(args.data_dir)
    normal_dir, abnormal_dir = folder_layout(root)
    good = _images(root / normal_dir) if normal_dir else []
    bad = []
    if abnormal_dir is not None and not placeholder_bad:
        bad = _images(root / abnormal_dir)
    return good[:limit], bad[:limit]


def calibrate(onnx_path: Path, args, placeholder_bad: bool) -> dict:
    import onnxruntime as ort

    good_paths, bad_paths = calibration_images(args, placeholder_bad)
    if not good_paths:
        raise SystemExit("no good images found for calibration")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_h = input_meta.shape[3]
    input_size = int(input_h) if isinstance(input_h, int) and input_h > 0 else args.image_size

    good_scores = [raw_score(session, input_name, _tensor(p, input_size)) for p in good_paths]
    bad_scores = [raw_score(session, input_name, _tensor(p, input_size)) for p in bad_paths]

    threshold = choose_threshold(good_scores, bad_scores)
    auc = auroc(good_scores, bad_scores)
    print(f"good images: {len(good_scores)}  raw score min/mean/max: "
          f"{min(good_scores):.4f} / {np.mean(good_scores):.4f} / {max(good_scores):.4f}")
    if bad_scores:
        print(f"bad images:  {len(bad_scores)}  raw score min/mean/max: "
              f"{min(bad_scores):.4f} / {np.mean(bad_scores):.4f} / {max(bad_scores):.4f}")
        print(f"AUROC (good vs bad): {auc:.4f}")
    else:
        print("bad images: 0 (threshold from good scores: mean + 3*std)")
    print(f"raw threshold: {threshold:.6f}  ->  score_scale: {2.0 * threshold:.6f}")

    return {
        "raw_threshold": round(threshold, 6),
        "score_scale": round(2.0 * threshold, 6),
        "calibration": {
            "good_images": len(good_scores),
            "bad_images": len(bad_scores),
            "good_raw_max": round(max(good_scores), 6),
            "bad_raw_min": round(min(bad_scores), 6) if bad_scores else None,
            "auroc": None if auc != auc else round(auc, 4),
        },
    }


def write_config(onnx_path: Path, args, calibration: dict) -> Path:
    config = {
        "model": args.model,
        "category": args.category,
        "input_size": [int(args.image_size), int(args.image_size)],
        # anomalib ONNX contains resize + ImageNet normalisation: pass RGB 0..1
        "normalization": "unit",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "score_threshold": 0.5,
        "score_scale": calibration.get("score_scale"),
        "raw_threshold": calibration.get("raw_threshold"),
        "mask_threshold": 0.5,
        "calibration": calibration.get("calibration"),
    }
    path = onnx_path.with_name("anomaly_config.yaml")
    path.write_text(
        "# Written by scripts/train_anomalib.py. Loaded by edge.pipeline next to anomaly.onnx.\n"
        + yaml.safe_dump(config, sort_keys=False)
    )
    return path


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    _, _, ExportType, Engine, _, _ = _import_anomalib()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datamodule = build_datamodule(args)
    placeholder_bad = bool(getattr(datamodule, "placeholder_bad", False))
    model = build_model(args)

    engine = Engine(max_epochs=1)
    print(f"training {args.model} ({args.backbone}) on {args.category} ...")
    engine.fit(model=model, datamodule=datamodule)
    try:
        engine.test(model=model, datamodule=datamodule)
    except Exception as exc:  # test metrics are optional for export
        logger.warning("anomalib test step failed (%s); continuing to export", exc)

    print("exporting to ONNX ...")
    export_path = engine.export(
        model=model,
        export_type=ExportType.ONNX,
        export_root=output_dir,
        input_size=(args.image_size, args.image_size),
    )
    source = find_exported_onnx(Path(export_path) if export_path else None, output_dir)
    target = output_dir / "anomaly.onnx"
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    print(f"ONNX model: {target}")

    calibration: dict = {}
    if not args.skip_calibration:
        print("calibrating score threshold with onnxruntime ...")
        calibration = calibrate(target, args, placeholder_bad)
    config_path = write_config(target, args, calibration)
    print(f"model config: {config_path}")
    print(f"use it with: python -m edge.pipeline --source 0 --model {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
