"""Unit tests for the AWS cloud client (no AWS calls; a fake S3 client is used)."""
from __future__ import annotations

import pytest

from cloud.aws_client import (
    AwsCloudClient,
    CloudReportError,
    DefectTelemetry,
    FAIL_STATUS,
)


class FakeS3:
    def __init__(self):
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)
        return {"ETag": "etag"}


def telemetry(**overrides) -> DefectTelemetry:
    values = dict(
        inspection_id="20261222T120000-abc123",
        part_id="bracket-07",
        timestamp="2026-12-22T12:00:00+00:00",
        defect_type="dimensional+surface",
        width_mm=20.086,
        height_mm=12.091,
        area_mm2=242.84,
        anomaly_score=0.91,
        reasons=["width 20.09 mm outside 40.00 +/- 0.50 mm", "surface anomaly score 0.910 >= 0.500"],
        pixels_per_mm=9.98,
    )
    values.update(overrides)
    return DefectTelemetry(**values)


# --- telemetry and metadata -------------------------------------------------


def test_status_defaults_to_fail():
    assert telemetry().status == FAIL_STATUS == "FAIL"


def test_measured_mm_string():
    assert telemetry().measured_mm == "20.09x12.09"


def test_s3_metadata_has_required_keys():
    meta = telemetry().to_s3_metadata()
    assert meta["measured_mm"] == "20.09x12.09"
    assert meta["defect_type"] == "dimensional+surface"
    assert meta["anomaly_score"] == "0.9100"
    assert meta["status"] == "FAIL"
    assert meta["part_id"] == "bracket-07"
    assert meta["inspection_id"] == "20261222T120000-abc123"
    assert meta["timestamp"] == "2026-12-22T12:00:00+00:00"
    assert meta["width_mm"] == "20.0860"
    assert meta["height_mm"] == "12.0910"
    assert meta["area_mm2"] == "242.8400"
    assert meta["pixels_per_mm"] == "9.9800"
    assert "width 20.09 mm" in meta["reasons"]
    # S3 user metadata must be ASCII.
    for key, value in meta.items():
        assert isinstance(key, str) and isinstance(value, str)
        value.encode("ascii")


def test_metadata_without_anomaly_score_is_empty():
    meta = telemetry(anomaly_score=None, defect_type="dimensional").to_s3_metadata()
    assert meta["anomaly_score"] == ""
    assert meta["defect_type"] == "dimensional"


def test_metadata_strips_non_ascii():
    meta = telemetry(part_id="pieces-caf\u00e9").to_s3_metadata()
    assert meta["part_id"] == "pieces-caf"


# --- key building -----------------------------------------------------------


def test_build_key_uses_date_part_and_id():
    client = AwsCloudClient(bucket="b", s3_client=FakeS3())
    assert (
        client.build_key(telemetry())
        == "defects/2026/12/22/bracket-07/20261222T120000-abc123.jpg"
    )


def test_build_key_sanitizes_part_id():
    client = AwsCloudClient(bucket="b", prefix="custom", s3_client=FakeS3())
    key = client.build_key(telemetry(part_id="part/one two"))
    assert key == "custom/2026/12/22/part_one_two/20261222T120000-abc123.jpg"


# --- upload -----------------------------------------------------------------


def test_upload_puts_jpeg_with_metadata():
    s3 = FakeS3()
    client = AwsCloudClient(bucket="metrology-defect-captures-me", s3_client=s3)
    key = client.upload_defect_image(b"\xff\xd8\xff\xe0fakejpeg", telemetry())

    assert len(s3.calls) == 1
    call = s3.calls[0]
    assert call["Bucket"] == "metrology-defect-captures-me"
    assert call["Key"] == key
    assert call["Body"] == b"\xff\xd8\xff\xe0fakejpeg"
    assert call["ContentType"] == "image/jpeg"
    assert call["Metadata"]["measured_mm"] == "20.09x12.09"
    assert call["Metadata"]["defect_type"] == "dimensional+surface"
    assert call["Metadata"]["anomaly_score"] == "0.9100"


def test_upload_refuses_non_fail_status():
    s3 = FakeS3()
    client = AwsCloudClient(bucket="b", s3_client=s3)
    with pytest.raises(CloudReportError):
        client.upload_defect_image(b"jpeg", telemetry(status="PASS"))
    assert s3.calls == []


def test_upload_refuses_empty_payload():
    s3 = FakeS3()
    client = AwsCloudClient(bucket="b", s3_client=s3)
    with pytest.raises(CloudReportError):
        client.upload_defect_image(b"", telemetry())
    assert s3.calls == []


def test_upload_wraps_s3_errors():
    class BrokenS3:
        def put_object(self, **kwargs):
            raise RuntimeError("network down")

    client = AwsCloudClient(bucket="b", s3_client=BrokenS3())
    with pytest.raises(CloudReportError, match="S3 upload failed"):
        client.upload_defect_image(b"jpeg", telemetry())


def test_empty_bucket_is_rejected():
    with pytest.raises(CloudReportError):
        AwsCloudClient(bucket="", s3_client=FakeS3())


# --- environment ------------------------------------------------------------


def test_from_env_reads_variables(monkeypatch):
    monkeypatch.setenv("AWS_S3_BUCKET", "metrology-defect-captures-me")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_DEFECT_PREFIX", "captures/")
    client = AwsCloudClient.from_env(s3_client=FakeS3())
    assert client.bucket == "metrology-defect-captures-me"
    assert client.prefix == "captures/"
    assert client.build_key(telemetry()).startswith("captures/2026/12/22/")


def test_from_env_requires_bucket(monkeypatch):
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    with pytest.raises(CloudReportError):
        AwsCloudClient.from_env(s3_client=FakeS3())
