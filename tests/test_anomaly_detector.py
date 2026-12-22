"""Unit tests for the ONNX anomaly detector (no trained model needed)."""
from __future__ import annotations

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from edge.anomaly_detector import (
    AnomalyDetectorError,
    DetectorConfig,
    OnnxAnomalyDetector,
    detector_config_from_yaml,
    normalize_score,
)


def make_onnx_model(
    path,
    score: float = 0.9,
    anomaly_map: np.ndarray = None,
    include_score: bool = True,
    input_size: int = 224,
):
    """Constant-output ONNX graph with pred_score [1] and/or anomaly_map [1,1,8,8]."""
    if anomaly_map is None:
        anomaly_map = np.zeros((8, 8), np.float32)
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, input_size, input_size]
    )
    outputs, nodes = [], []
    if include_score:
        outputs.append(helper.make_tensor_value_info("pred_score", TensorProto.FLOAT, [1]))
        nodes.append(
            helper.make_node(
                "Constant",
                [],
                ["pred_score"],
                value=numpy_helper.from_array(np.array([score], np.float32), name="score_value"),
            )
        )
    outputs.append(
        helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, 8, 8])
    )
    nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["anomaly_map"],
            value=numpy_helper.from_array(
                anomaly_map.astype(np.float32).reshape(1, 1, 8, 8), name="map_value"
            ),
        )
    )
    graph = helper.make_graph(nodes, "constant_anomaly", [input_info], outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def crop_image(width: int = 120, height: int = 80) -> np.ndarray:
    return np.full((height, width, 3), 120, np.uint8)


# --- score normalisation ----------------------------------------------------


def test_normalize_score_probability_is_kept():
    assert normalize_score(0.4) == pytest.approx(0.4)
    assert normalize_score(0.0) == 0.0
    assert normalize_score(1.0) == 1.0


def test_normalize_score_with_scale():
    assert normalize_score(4.0, score_scale=8.0) == pytest.approx(0.5)
    assert normalize_score(20.0, score_scale=8.0) == 1.0  # clipped
    assert normalize_score(-1.0, score_scale=8.0) == 0.0


def test_normalize_score_without_scale_squashes():
    assert normalize_score(3.0) == pytest.approx(0.75)
    assert normalize_score(0.0) == 0.0


def test_normalize_score_rejects_bad_scale():
    with pytest.raises(ValueError):
        normalize_score(1.0, score_scale=0.0)


# --- ONNX detector ----------------------------------------------------------


def test_onnx_detector_score_heatmap_and_mask(tmp_path):
    hotspot = np.zeros((8, 8), np.float32)
    hotspot[2, 2] = 5.0
    path = make_onnx_model(tmp_path / "model.onnx", score=0.9, anomaly_map=hotspot)
    detector = OnnxAnomalyDetector(str(path), DetectorConfig(score_threshold=0.5))

    assert detector.config.input_size == (224, 224)  # read from the model input shape
    result = detector.score(crop_image(120, 80))

    assert result.score == pytest.approx(0.9)
    assert result.is_defect is True
    assert result.heatmap is not None
    assert result.heatmap.shape == (80, 120)
    assert result.heatmap.dtype == np.float32
    assert float(result.heatmap.max()) == pytest.approx(1.0)
    assert float(result.heatmap.min()) >= 0.0
    assert result.mask is not None
    assert result.mask.shape == (80, 120)
    assert result.mask.dtype == bool
    assert 0 < int(result.mask.sum()) < result.mask.size // 2


def test_onnx_detector_below_threshold_is_not_defect(tmp_path):
    path = make_onnx_model(tmp_path / "model.onnx", score=0.2)
    detector = OnnxAnomalyDetector(str(path), DetectorConfig(score_threshold=0.5))

    result = detector.score(crop_image())
    assert result.score == pytest.approx(0.2)
    assert result.is_defect is False
    # A flat (all-zero) anomaly map normalises to zeros and an empty mask.
    assert result.mask is not None
    assert int(result.mask.sum()) == 0


def test_onnx_detector_uses_map_max_when_score_missing(tmp_path):
    hotspot = np.zeros((8, 8), np.float32)
    hotspot[4, 4] = 10.0
    path = make_onnx_model(
        tmp_path / "map_only.onnx", anomaly_map=hotspot, include_score=False
    )
    config = DetectorConfig(score_threshold=0.5, score_scale=20.0)
    detector = OnnxAnomalyDetector(str(path), config)

    result = detector.score(crop_image())
    assert result.score == pytest.approx(0.5)  # 10 / 20
    assert result.is_defect is True  # score >= threshold


def test_onnx_detector_missing_model_raises(tmp_path):
    with pytest.raises(AnomalyDetectorError):
        OnnxAnomalyDetector(str(tmp_path / "missing.onnx"))


def test_onnx_preprocess_modes(tmp_path):
    path = make_onnx_model(tmp_path / "model.onnx")
    white = np.full((50, 50, 3), 255, np.uint8)

    unit = OnnxAnomalyDetector(
        str(path), DetectorConfig(normalization="unit"), providers=["CPUExecutionProvider"]
    )
    tensor = unit.preprocess(white)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor, 1.0)

    imagenet = OnnxAnomalyDetector(
        str(path), DetectorConfig(normalization="imagenet"), providers=["CPUExecutionProvider"]
    )
    tensor = imagenet.preprocess(white)
    assert float(tensor[0, 0, 0, 0]) == pytest.approx((1.0 - 0.485) / 0.229, abs=1e-3)


def test_onnx_preprocess_rejects_unknown_normalization(tmp_path):
    path = make_onnx_model(tmp_path / "model.onnx")
    with pytest.raises(AnomalyDetectorError):
        OnnxAnomalyDetector(str(path), DetectorConfig(normalization="bogus"))


# --- detector config from YAML ----------------------------------------------


def test_detector_config_from_yaml(tmp_path):
    path = tmp_path / "anomaly_config.yaml"
    path.write_text(
        "input_size: [64, 64]\n"
        "normalization: unit\n"
        "mean: [0.5, 0.5, 0.5]\n"
        "std: [0.25, 0.25, 0.25]\n"
        "score_threshold: 0.4\n"
        "score_scale: 2.5\n"
        "mask_threshold: 0.3\n"
    )
    config = detector_config_from_yaml(path)
    assert config.input_size == (64, 64)
    assert config.normalization == "unit"
    assert config.mean == (0.5, 0.5, 0.5)
    assert config.std == (0.25, 0.25, 0.25)
    assert config.score_threshold == pytest.approx(0.4)
    assert config.score_scale == pytest.approx(2.5)
    assert config.mask_threshold == pytest.approx(0.3)

    # An explicit threshold (from configs/thresholds.yaml) wins.
    override = detector_config_from_yaml(path, score_threshold=0.65)
    assert override.score_threshold == pytest.approx(0.65)


def test_detector_config_from_yaml_rejects_bad_normalization(tmp_path):
    path = tmp_path / "anomaly_config.yaml"
    path.write_text("normalization: weird\n")
    with pytest.raises(AnomalyDetectorError):
        detector_config_from_yaml(path)


def test_config_saved_by_readme_flow_matches(tmp_path):
    """A config with only input_size works with defaults for the rest."""
    path = tmp_path / "anomaly_config.yaml"
    path.write_text("input_size: [32, 32]\n")
    config = detector_config_from_yaml(path)
    assert config.input_size == (32, 32)
    assert config.normalization == "imagenet"
    assert config.score_scale is None
    assert config.score_threshold == pytest.approx(0.5)


# keep cv2 import used for linters even if helpers change
assert cv2 is not None
