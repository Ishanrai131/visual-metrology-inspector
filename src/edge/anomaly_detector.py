"""Surface defect (anomaly) detection.

Two backends share the same small interface:

``OnnxAnomalyDetector``
    Runs an ONNX model exported from PyTorch (for example a binary classifier
    trained on good and defective parts). Needs only ``onnxruntime``.

``PatchCoreDetector``
    Nearest-neighbour anomaly scoring against a PatchCore memory bank built
    from good parts. Needs the optional ``torch`` and ``torchvision`` packages.

Both return an :class:`AnomalyResult` with a score, a defect flag and an
optional heat map.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class AnomalyDetectorError(RuntimeError):
    """Raised when a detector model cannot be loaded or run."""


@dataclass(frozen=True)
class AnomalyResult:
    """Anomaly score for one image."""

    score: float
    is_defect: bool
    heatmap: Optional[np.ndarray] = None


@dataclass(frozen=True)
class DetectorConfig:
    """Preprocessing settings for an ONNX anomaly model."""

    input_size: Tuple[int, int] = (224, 224)  # (width, height)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    score_threshold: float = 0.5


class OnnxAnomalyDetector:
    """Run an ONNX anomaly model on a BGR image."""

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
        available = ort.get_available_providers()
        if providers is None:
            providers = [
                name
                for name in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
                if name in available
            ]
        self._session = ort.InferenceSession(str(model_path), providers=list(providers))
        self._input_name = self._session.get_inputs()[0].name

    @property
    def score_threshold(self) -> float:
        return self.config.score_threshold

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        """Resize, normalise and convert to an NCHW float32 batch."""
        cfg = self.config
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, cfg.input_size, interpolation=cv2.INTER_LINEAR)
        array = resized.astype(np.float32) / 255.0
        array = (array - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(
            cfg.std, dtype=np.float32
        )
        return np.ascontiguousarray(np.transpose(array, (2, 0, 1))[None, ...], dtype=np.float32)

    def score(self, image_bgr: np.ndarray) -> AnomalyResult:
        """Return the anomaly score of one BGR image."""
        outputs = self._session.run(None, {self._input_name: self.preprocess(image_bgr)})
        raw = float(np.asarray(outputs[0]).reshape(-1)[0])

        # Accept a probability in [0, 1] or a raw logit.
        if not 0.0 <= raw <= 1.0:
            raw = 1.0 / (1.0 + math.exp(-raw))
        return AnomalyResult(score=raw, is_defect=raw >= self.config.score_threshold)


class PatchCoreDetector:
    """PatchCore-style anomaly detector with a saved memory bank.

    The memory bank is a ``.npz`` file with:

    - ``embeddings``: float array of shape (N, C), patch embeddings of good parts
    - ``image_size``: optional float array [width, height] used at extraction

    The image score is the largest nearest-neighbour distance over all patches.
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
        """Return the anomaly score and a heat map for one BGR image."""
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
