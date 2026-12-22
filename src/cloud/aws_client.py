"""AWS client that reports a failed part.

Only a FAIL inspection is uploaded: a dimensional out-of-spec result, a surface
anomaly above the threshold, or both. PASS frames never leave the device.

On a failure the edge encodes the annotated frame (red box, mm measurements,
defect heat map) as JPEG in memory with ``cv2.imencode(".jpg", frame)`` and
puts it into S3 with the telemetry as S3 object metadata:

    measured_mm    "20.09x12.09"  (width x height in mm)
    defect_type    "dimensional" | "surface" | "dimensional+surface" | "none"
    anomaly_score  0.0-1.0, or empty when no anomaly model ran
    part_id, timestamp, inspection_id, status ("FAIL"), width_mm, height_mm,
    area_mm2, pixels_per_mm, reasons

The upload triggers ``infrastructure/lambda_function.py`` (S3 ObjectCreated),
which writes the telemetry to DynamoDB and sends an SNS and/or Slack alert.

Environment variables (read by :meth:`AwsCloudClient.from_env`):

``AWS_S3_BUCKET``
    Target bucket, for example ``metrology-defect-captures-<your-name>``.
``AWS_REGION`` / ``AWS_DEFAULT_REGION``
    AWS region (optional, boto3 default if unset).
``AWS_DEFECT_PREFIX``
    Key prefix for defect images (default ``defects/``).

Credentials come from the standard boto3 chain (environment variables,
``~/.aws/credentials`` or an IAM role). They are never stored in this repo.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

FAIL_STATUS = "FAIL"


class CloudReportError(RuntimeError):
    """Raised when a defect report cannot be sent."""


@dataclass
class DefectTelemetry:
    """Telemetry for one failed inspection, sent as S3 object metadata."""

    inspection_id: str
    part_id: str
    timestamp: str  # ISO-8601 UTC
    width_mm: float
    height_mm: float
    area_mm2: float
    anomaly_score: Optional[float]
    reasons: List[str]
    pixels_per_mm: float
    status: str = FAIL_STATUS
    defect_type: str = "none"  # dimensional | surface | dimensional+surface | none

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def measured_mm(self) -> str:
        """Width x height in millimetres, for example ``20.09x12.09``."""
        return f"{self.width_mm:.2f}x{self.height_mm:.2f}"

    def to_s3_metadata(self) -> Dict[str, str]:
        """Flatten to ASCII S3 user metadata for the upload request."""
        fields: Dict[str, Any] = {
            "inspection_id": self.inspection_id,
            "part_id": self.part_id,
            "timestamp": self.timestamp,
            "status": self.status,
            "defect_type": self.defect_type,
            "measured_mm": self.measured_mm,
            "width_mm": f"{self.width_mm:.4f}",
            "height_mm": f"{self.height_mm:.4f}",
            "area_mm2": f"{self.area_mm2:.4f}",
            "anomaly_score": "" if self.anomaly_score is None else f"{self.anomaly_score:.4f}",
            "pixels_per_mm": f"{self.pixels_per_mm:.4f}",
            "reasons": "; ".join(self.reasons),
        }
        return {key: _ascii(str(value))[:1900] for key, value in fields.items()}


def _ascii(text: str) -> str:
    return text.encode("ascii", "ignore").decode("ascii").replace("\n", " ").replace("\r", " ")


class AwsCloudClient:
    """Uploads annotated defect captures to S3 with telemetry metadata."""

    def __init__(
        self,
        bucket: str,
        region: Optional[str] = None,
        prefix: str = "defects/",
        s3_client: Any = None,
    ) -> None:
        if not bucket:
            raise CloudReportError("bucket name must not be empty")
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        if s3_client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise CloudReportError("boto3 is not installed") from exc
            s3_client = boto3.client("s3", region_name=region)
        self._s3 = s3_client

    @classmethod
    def from_env(cls, s3_client: Any = None) -> "AwsCloudClient":
        """Build a client from environment variables."""
        bucket = os.environ.get("AWS_S3_BUCKET", "")
        if not bucket:
            raise CloudReportError("AWS_S3_BUCKET is not set")
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        return cls(
            bucket=bucket,
            region=region,
            prefix=os.environ.get("AWS_DEFECT_PREFIX", "defects/"),
            s3_client=s3_client,
        )

    @staticmethod
    def _date_path(timestamp: str) -> str:
        try:
            moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError:
            moment = datetime.utcnow()
        return moment.strftime("%Y/%m/%d")

    def build_key(self, telemetry: DefectTelemetry) -> str:
        """S3 key: <prefix>/<YYYY>/<MM>/<DD>/<part_id>/<inspection_id>.jpg"""
        safe_part = "".join(c if c.isalnum() or c in "-_" else "_" for c in telemetry.part_id)
        safe_id = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in telemetry.inspection_id
        )
        return f"{self.prefix}{self._date_path(telemetry.timestamp)}/{safe_part}/{safe_id}.jpg"

    def upload_defect_image(self, image_jpeg: bytes, telemetry: DefectTelemetry) -> str:
        """Upload one annotated FAIL capture. Returns the S3 object key.

        A non-FAIL status is rejected so PASS frames never cost bandwidth.
        """
        if telemetry.status != FAIL_STATUS:
            raise CloudReportError(
                f"refusing to upload status {telemetry.status!r}: only {FAIL_STATUS} inspections are sent"
            )
        if not image_jpeg:
            raise CloudReportError("image payload is empty")

        key = self.build_key(telemetry)
        try:
            self._s3.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=image_jpeg,
                ContentType="image/jpeg",
                Metadata=telemetry.to_s3_metadata(),
            )
        except Exception as exc:
            raise CloudReportError(f"S3 upload failed for {key}: {exc}") from exc
        logger.info("uploaded %s defect capture to s3://%s/%s", telemetry.defect_type, self.bucket, key)
        return key
