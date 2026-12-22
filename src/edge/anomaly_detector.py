"""Surface defect (anomaly) detection.

``OnnxAnomalyDetector``
    Runs an ONNX model on the cropped part image with onnxruntime. It accepts
    the ONNX files exported by Intel anomalib (Padim / Patchcore), or any
    model that outputs a score and/or an anomaly map:

    - ``pred_score`` (scalar) or the largest sample of the map gives the raw
      score, which is normalised to 0.0-1.0.
    - ``anomaly_map`` (``[1, 1, H, W]``) is normalised to a 0.0-1.0 heat map
      with the same size as the input crop, plus a boolean mask where the
      heat map is at or above ``mask_threshold``.

``PatchCoreDetector``
    Nearest-neighbour anomaly scoring against a PatchCore memory bank built
    from good parts. Needs the optional ``torch`` and ``torchvision`` packages.

Score normalisation (``normalize_score``):

- If ``score_scale`` is set: ``score = clip(raw / score_scale, 0, 1)``. The
  training script sets ``score_scale = 2 * raw_threshold``, so the calibrated
  threshold is a normalised score of 0.5.
- If ``score_scale`` is not set and the raw value is already in 0..1 (for
  example a classifier probability), it is used as is.
- Otherwise the raw value is squashed with ``raw / (raw + 1)`` and a warning
  is logged.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

NORMALIZATIONS = ("imagenet", "unit", "raw")


class AnomalyDetectorError(RuntimeError):
    """Raised when a detector model cannot be loaded or run."""


@dataclass(frozen=True)
class AnomalyResult:
    """Anomaly score for one cropped part image."""

    score: float  # 0.0 to 1.0, higher means more anomalous
    is_defect: bool
    heatmap: Optional[np.ndarray] = None  # float32 0..1, same size as the input crop
    mask: Optional[np.ndarray] = None  # bool, heatmap >= mask_threshold


@dataclass(frozen=True)
class DetectorConfig:
    """Preprocessing and threshold settings for an ONNX anomaly model."""

    input_size: Tuple[int, int] = (224, 224)  # (width, height)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    normalization: str = "imagenet"  # "imagenet" | "unit" (RGB 0..1) | "raw"
    score_threshold: float = 0.5  # in the normalised 0..1 score space
    score_scale: Optional[float] = None  # raw score that maps to 1.0
    mask_threshold: float = 0.5  # heat map cut-off for the defect mask


def normalize_score(raw: float, score_scale: Optional[float] = None) -> float:
    """Map a raw model score to 0.0-1.0."""
    raw = float(raw)
    if score_scale is not None:
        if score_scale <= 0:
            raise ValueError("score_scale must be positive")
        value = raw / float(score_scale)
    elif 0.0 <= raw <= 1.0:
        value = raw
    else:
        logger.warning(
            "raw anomaly score %.4f is outside [0, 1] and score_scale is not set; squashing",
            raw,
        )
        value = raw / (raw + 1.0) if raw >= 0 else 0.0
    return float(min(1.0, max(0.0, value)))


def _normalize_map(anomaly_map: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    """Resize an anomaly map to the crop size and min-max normalise to 0..1."""
    grid = np.asarray(anomaly_map, dtype=np.float32)
    grid = cv2.resize(grid, (int(size_wh[0]), int(size_wh[1])), interpolation=cv2.INTER_LINEAR)
    grid = grid - float(grid.min())
    peak = float(grid.max())
    if peak > 0:
        grid = grid / peak
    return np.clip(grid, 0.0, 1.0).astype(np.float32)


def detector_config_from_yaml(
    path: Path, score_threshold: Optional[float] = None
) -> DetectorConfig:
    """Read a DetectorConfig from the YAML written by scripts/train_anomalib.py.

    An explicit ``score_threshold`` argument (from configs/thresholds.yaml)
    wins over the value in the file.
    """
    data = yaml.safe_load(Path(path).read_text()) or {}
    defaults = DetectorConfig()

    size = data.get("input_size", defaults.input_size)
    mean = data.get("mean", defaults.mean)
    std = data.get("std", defaults.std)
    normalization = str(data.get("normalization", defaults.normalization))
    if normalization not in NORMALIZATIONS:
        raise AnomalyDetectorError(
            f"{path}: normalization must be one of {NORMALIZATIONS}, got {normalization!r}"
        )

    threshold = defaults.score_threshold
    if score_threshold is not None:
        threshold = float(score_threshold)
    elif "score_threshold" in data:
        threshold = float(data["score_threshold"])

    scale = data.get("score_scale")
    score_scale = None if scale in (None, "") else float(scale)

    return DetectorConfig(
        input_size=(int(size[0]), int(size[1])),
        mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        std=(float(std[0]), float(std[1]), float(std[2])),
        normalization=normalization,
        score_threshold=threshold,
        score_scale=score_scale,
        mask_threshold=float(data.get("mask_threshold", defaults.mask_threshold)),
    )


class OnnxAnomalyDetector:
    """Run an ONNX anomaly model on a cropped BGR part image."""

    def __init__(
        self,
        model_path: str,
        config: Optional[DetectorConfig] = None,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise AnomalyDetectorError("onnxruntime is not installed") from exc

        if not Path(model_path).is_file():
            raise AnomalyDetectorError(f"model file not found: {model_path}")

        self.config = config or DetectorConfig()
        if self.config.normalization not in NORMALIZATIONS:
            raise AnomalyDetectorError(
                f"normalization must be one of {NORMALIZATIONS}, got {self.config.normalization!r}"
            )

        available = ort.get_available_providers()
        if providers is None:
            providers = [
                name
                for name in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
                if name in available
            ]
        self._session = ort.InferenceSession(str(model_path), providers=list(providers))
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        self._output_names = [output.name for output in self._session.get_outputs()]

        # A static NCHW input shape in the model wins over the config default.
        shape = list(input_meta.shape)
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            self.config = replace(
                self.config, input_size=(int(shape[3]), int(shape[2]))
            )

    @property
    def score_threshold(self) -> float:
        return self.config.score_threshold

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        """Resize, scale/normalise and convert to an NCHW float32 batch."""
        cfg = self.config
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, cfg.input_size, interpolation=cv2.INTER_LINEAR)
        array = resized.astype(np.float32)
        if cfg.normalization == "imagenet":
            array = array / 255.0
            array = (array - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(
                cfg.std, dtype=np.float32
            )
        elif cfg.normalization == "unit":
            array = array / 255.0
        # "raw": keep 0..255 values as they are
        return np.ascontiguousarray(np.transpose(array, (2, 0, 1))[None, ...], dtype=np.float32)

    def raw_outputs(self, image_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """Run the model and return the outputs keyed by output name."""
        values = self._session.run(None, {self._input_name: self.preprocess(image_bgr)})
        return {name: np.asarray(value) for name, value in zip(self._output_names, values)}

    @staticmethod
    def _split_outputs(outputs: Dict[str, np.ndarray]) -> Tuple[float, Optional[np.ndarray]]:
        """Find the raw score and the anomaly map among the model outputs."""
        score_candidates = []
        map_candidates = []
        for name, value in outputs.items():
            array = np.asarray(value)
            lower = name.lower()
            if array.dtype == np.bool_ or "label" in lower or "mask" in lower:
                continue  # pred_label / pred_mask are not score inputs
            if array.size == 1:
                if "score" in lower or "logit" in lower:
                    score_candidates.insert(0, float(array.reshape(-1)[0]))
                else:
                    score_candidates.append(float(array.reshape(-1)[0]))
            elif array.ndim >= 2:
                if "map" in lower:
                    map_candidates.insert(0, array)
                else:
                    map_candidates.append(array)

        anomaly_map: Optional[np.ndarray] = None
        if map_candidates:
            grid = np.squeeze(map_candidates[0]).astype(np.float32)
            if grid.ndim > 2:  # multi-channel maps: take the max over channels
                grid = grid.reshape(-1, *grid.shape[-2:]).max(axis=0)
            if grid.ndim == 2 and grid.size > 1:
                anomaly_map = grid

        raw_score = score_candidates[0] if score_candidates else None
        if raw_score is None and anomaly_map is not None:
            raw_score = float(anomaly_map.max())
        if raw_score is None:
            raise AnomalyDetectorError("ONNX model returned no usable score or anomaly map")
        return float(raw_score), anomaly_map

    def score(self, image_bgr: np.ndarray) -> AnomalyResult:
        """Score one cropped part image (BGR). Returns score 0..1, flag, heatmap, mask."""
        raw_score, anomaly_map = self._split_outputs(self.raw_outputs(image_bgr))
        value = normalize_score(raw_score, self.config.score_scale)

        heatmap: Optional[np.ndarray] = None
        mask: Optional[np.ndarray] = None
        if anomaly_map is not None:
            height, width = image_bgr.shape[:2]
            heatmap = _normalize_map(anomaly_map, (width, height))
            mask = heatmap >= self.config.mask_threshold

        return AnomalyResult(
            score=value,
            is_defect=value >= self.config.score_threshold,
            heatmap=heatmap,
            mask=mask,
        )


class PatchCoreDetector:
    """PatchCore-style anomaly detector with a saved memory bank.

    The memory bank is a ``.npz`` file with:

    - ``embeddings``: float array of shape (N, 256), patch embeddings of good parts
    - ``image_size``: optional float array [width, height] used at extraction

    The image score is the largest nearest-neighbour distance over all patches.
    It is a raw distance (not normalised to 0..1); the threshold is in distance
    units. Prefer the ONNX path for the edge.
    """

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        memory_bank_path: str,
        score_threshold: float = 0.5,
        input_size: Tuple[int, int] = (224, 224),
    ) -> None:
        try:
            import torch
            import torch.nn.functional as functional
            from torchvision import models
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise AnomalyDetectorError(
                "PatchCore needs torch and torchvision (pip install torch torchvision)"
            ) from exc

        if not Path(memory_bank_path).is_file():
            raise AnomalyDetectorError(f"memory bank not found: {memory_bank_path}")

        self._torch = torch
        self._functional = functional
        self.score_threshold = float(score_threshold)
        self._input_size = input_size
        self._embedding_dim: Optional[int] = None

        net = models.resnet18(weights=None)
        self._trunk = torch.nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,  # 256 channels, stride 16
        ).eval()
        self._embedding_dim = 256

        data = np.load(memory_bank_path)
        if "image_size" in data:
            size = np.asarray(data["image_size"]).reshape(-1)
            self._input_size = (int(size[0]), int(size[1]))
        bank = np.asarray(data["embeddings"], dtype=np.float32)
        if bank.ndim != 2 or bank.shape[1] != self._embedding_dim:
            raise AnomalyDetectorError(
                f"memory bank embeddings must have shape (N, {self._embedding_dim}), got {bank.shape}"
            )
        self._bank = torch.from_numpy(np.ascontiguousarray(bank))

    def _extract_patches(self, image_bgr: np.ndarray):
        torch = self._torch
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self._input_size, interpolation=cv2.INTER_LINEAR)
        array = resized.astype(np.float32) / 255.0
        array = (array - np.asarray(self._IMAGENET_MEAN, np.float32)) / np.asarray(
            self._IMAGENET_STD, np.float32
        )
        tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(array, (2, 0, 1))[None, ...]))
        with torch.no_grad():
            features = self._trunk(tensor)
            features = self._functional.avg_pool2d(features, 3, stride=1, padding=1)
        patches = features[0].flatten(1).transpose(0, 1).contiguous()  # (H*W, C)
        return patches, int(features.shape[-2]), int(features.shape[-1])

    def score(self, image_bgr: np.ndarray) -> AnomalyResult:
        """Return the raw anomaly score and a heat map for one BGR image."""
        torch = self._torch
        patches, height, width = self._extract_patches(image_bgr)
        with torch.no_grad():
            distances = torch.cdist(patches, self._bank)
            nearest = distances.min(dim=1).values
        score = float(nearest.max())
        grid = nearest.reshape(height, width).numpy()
        heatmap = cv2.resize(
            grid, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        heatmap -= heatmap.min()
        peak = float(heatmap.max())
        if peak > 0:
            heatmap /= peak
        return AnomalyResult(score=score, is_defect=score >= self.score_threshold, heatmap=heatmap)
