"""AWS Lambda handler for defect reports.

Trigger: S3 ``ObjectCreated`` event for keys under ``defects/`` (prefix filter
on the bucket notification). For each uploaded defect image the handler:

1. reads the telemetry from the S3 object metadata (set by the edge),
2. writes one item to DynamoDB,
3. publishes an alert to SNS.

Environment variables:

``TABLE_NAME``      DynamoDB table (partition key: ``inspection_id``)
``SNS_TOPIC_ARN``   SNS topic for alerts
``DEFECT_PREFIX``   key prefix to accept (default ``defects/``)
"""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Dict

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

DEFECT_PREFIX = os.environ.get("DEFECT_PREFIX", "defects/")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

_s3 = boto3.client("s3")
_dynamodb = boto3.resource("dynamodb")
_sns = boto3.client("sns")


def _decimal(value: Any) -> Decimal | None:
    """DynamoDB cannot store floats; convert to Decimal safely."""
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _build_item(bucket: str, key: str, event_time: str) -> Dict[str, Any]:
    head = _s3.head_object(Bucket=bucket, Key=key)
    meta = head.get("Metadata", {}) or {}

    reasons = [r.strip() for r in meta.get("reasons", "").split(";") if r.strip()]
    item: Dict[str, Any] = {
        "inspection_id": meta.get("inspection-id") or key.rsplit("/", 1)[-1].rsplit(".", 1)[0],
        "part_id": meta.get("part-id", "unknown"),
        "timestamp": meta.get("timestamp", event_time),
        "image_bucket": bucket,
        "image_key": key,
        "image_bytes": int(head.get("ContentLength", 0)),
        "anomaly_score": _decimal(meta.get("anomaly-score")),
        "measurements_mm": {
            "width": _decimal(meta.get("width-mm")),
            "height": _decimal(meta.get("height-mm")),
            "area": _decimal(meta.get("area-mm2")),
        },
        "pixels_per_mm": _decimal(meta.get("pixels-per-mm")),
        "reasons": reasons,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    return item


def _publish_alert(item: Dict[str, Any]) -> str | None:
    topic_arn = os.environ.get("SNS_TOPIC_ARN")
    if not topic_arn:
        logger.warning("SNS_TOPIC_ARN is not set; alert skipped")
        return None
    message = {
        "event": "defect_detected",
        "inspection_id": item["inspection_id"],
        "part_id": item["part_id"],
        "timestamp": item["timestamp"],
        "reasons": item["reasons"],
        "anomaly_score": item["anomaly_score"],
        "measurements_mm": item["measurements_mm"],
        "image": f"s3://{item['image_bucket']}/{item['image_key']}",
    }
    response = _sns.publish(
        TopicArn=topic_arn,
        Subject=f"Defect detected: {item['part_id']}"[:100],
        Message=json.dumps(message, default=str),
    )
    return response.get("MessageId")


def handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Lambda entry point for an S3 ObjectCreated event."""
    table_name = os.environ.get("TABLE_NAME")
    if not table_name:
        raise RuntimeError("TABLE_NAME environment variable is not set")

    processed = 0
    skipped = 0

    for record in event.get("Records", []):
        s3_info = record.get("s3", {})
        bucket = s3_info.get("bucket", {}).get("name")
        key = urllib.parse.unquote_plus(s3_info.get("object", {}).get("key", ""))
        event_time = record.get("eventTime", datetime.now(timezone.utc).isoformat())

        if not bucket or not key:
            skipped += 1
            continue
        if not key.startswith(DEFECT_PREFIX) or not key.lower().endswith(IMAGE_SUFFIXES):
            logger.info("skip key %s", key)
            skipped += 1
            continue

        try:
            item = _build_item(bucket, key, event_time)
            _dynamodb.Table(table_name).put_item(Item=item)
            message_id = _publish_alert(item)
            logger.info(
                "recorded inspection %s for part %s (alert %s)",
                item["inspection_id"],
                item["part_id"],
                message_id or "skipped",
            )
            processed += 1
        except Exception:
            # Re-raise so the event goes to the Lambda retry / DLQ path.
            logger.exception("failed to process s3://%s/%s", bucket, key)
            raise

    return {"statusCode": 200, "body": json.dumps({"processed": processed, "skipped": skipped})}
