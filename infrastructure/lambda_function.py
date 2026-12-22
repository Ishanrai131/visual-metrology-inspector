"""AWS Lambda handler for defect captures.

Trigger: S3 ``ObjectCreated:*`` on keys under ``defects/`` (set by the bucket
notification in infrastructure/template.yaml). For each uploaded FAIL capture:

1. read the telemetry from the S3 object metadata (set by the edge),
2. write one structured record to DynamoDB (table InspectionTelemetry,
   partition key part_id, sort key timestamp),
3. send an alert on every configured channel:
   - SNS topic (email subscription if ALERT email is set), and/or
   - Slack incoming webhook.

Environment variables:

``TABLE_NAME``        DynamoDB table (default ``InspectionTelemetry``)
``SNS_TOPIC_ARN``     SNS topic for alerts (optional)
``SLACK_WEBHOOK_URL`` Slack incoming webhook URL (optional, NoEcho)
``DEFECT_PREFIX``     key prefix to accept (default ``defects/``)
"""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

DEFECT_PREFIX = os.environ.get("DEFECT_PREFIX", "defects/")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

# Clients are created lazily so unit tests can inject fakes.
_s3 = None
_dynamodb = None
_sns = None


def _init_clients() -> None:
    global _s3, _dynamodb, _sns
    if _s3 is None:
        _s3 = boto3.client("s3")
    if _dynamodb is None:
        _dynamodb = boto3.resource("dynamodb")
    if _sns is None:
        _sns = boto3.client("sns")


def _decimal(value: Any) -> Optional[Decimal]:
    """DynamoDB cannot store floats; convert to Decimal safely."""
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _clean(value: Any) -> Any:
    """Drop None and empty strings; DynamoDB rejects empty string values."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            item = _clean(item)
            if item is not None and item != "" and item != {}:
                cleaned[key] = item
        return cleaned
    if isinstance(value, list):
        return [v for v in value if v not in (None, "")]
    return value


def _build_item(bucket: str, key: str, event_time: str) -> Dict[str, Any]:
    head = _s3.head_object(Bucket=bucket, Key=key)
    meta = head.get("Metadata", {}) or {}
    reasons = [r.strip() for r in meta.get("reasons", "").split(";") if r.strip()]

    item: Dict[str, Any] = {
        # Table keys: part_id (partition) + timestamp (sort)
        "part_id": meta.get("part_id", "unknown"),
        "timestamp": meta.get("timestamp", event_time),
        "inspection_id": meta.get("inspection_id") or key.rsplit("/", 1)[-1].rsplit(".", 1)[0],
        "status": meta.get("status", "FAIL"),
        "defect_type": meta.get("defect_type", "unknown"),
        "measured_mm": meta.get("measured_mm", ""),
        "anomaly_score": _decimal(meta.get("anomaly_score")),
        "measurements_mm": {
            "width": _decimal(meta.get("width_mm")),
            "height": _decimal(meta.get("height_mm")),
            "area": _decimal(meta.get("area_mm2")),
        },
        "pixels_per_mm": _decimal(meta.get("pixels_per_mm")),
        "reasons": reasons,
        "image_bucket": bucket,
        "image_key": key,
        "image_bytes": int(head.get("ContentLength", 0)) or None,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    return _clean(item)


def _publish_sns(item: Dict[str, Any]) -> Optional[str]:
    topic_arn = os.environ.get("SNS_TOPIC_ARN")
    if not topic_arn:
        return None
    message = {
        "event": "defect_detected",
        "part_id": item.get("part_id"),
        "timestamp": item.get("timestamp"),
        "inspection_id": item.get("inspection_id"),
        "defect_type": item.get("defect_type"),
        "measured_mm": item.get("measured_mm"),
        "anomaly_score": item.get("anomaly_score"),
        "reasons": item.get("reasons", []),
        "image": f"s3://{item['image_bucket']}/{item['image_key']}",
    }
    response = _sns.publish(
        TopicArn=topic_arn,
        Subject=f"Defect detected: {item.get('part_id', 'unknown')}"[:100],
        Message=json.dumps(message, default=str),
    )
    return response.get("MessageId")


def _post_slack(webhook_url: str, item: Dict[str, Any]) -> None:
    lines = [
        f"*Defect detected* - part `{item.get('part_id')}` ({item.get('defect_type')})",
        f"measured: {item.get('measured_mm', 'n/a')} mm | anomaly score: {item.get('anomaly_score', 'n/a')}",
        f"reasons: {'; '.join(item.get('reasons', [])) or 'n/a'}",
        f"image: s3://{item['image_bucket']}/{item['image_key']}",
    ]
    payload = {"text": "\n".join(lines)}
    request = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 - fixed env URL
        status = getattr(response, "status", 200)
        if status and status >= 300:
            logger.warning("Slack webhook returned HTTP %s", status)


def _send_alerts(item: Dict[str, Any]) -> List[str]:
    sent: List[str] = []
    try:
        message_id = _publish_sns(item)
        if message_id:
            sent.append("sns")
    except Exception:  # an alert failure must not block the DynamoDB record
        logger.exception("SNS publish failed for %s", item.get("inspection_id"))

    webhook = os.environ.get("SLACK_WEBHOOK_URL", "")
    if webhook:
        try:
            _post_slack(webhook, item)
            sent.append("slack")
        except Exception:
            logger.exception("Slack alert failed for %s", item.get("inspection_id"))

    if not sent:
        logger.warning("no SNS_TOPIC_ARN or SLACK_WEBHOOK_URL set; alert skipped")
    return sent


def handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Lambda entry point for an S3 ObjectCreated event."""
    _init_clients()

    table_name = os.environ.get("TABLE_NAME", "InspectionTelemetry")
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
            channels = _send_alerts(item)
            logger.info(
                "recorded %s for part %s at %s (alerts: %s)",
                item.get("inspection_id"),
                item.get("part_id"),
                item.get("timestamp"),
                ",".join(channels) or "none",
            )
            processed += 1
        except Exception:
            # Re-raise so the event goes to the Lambda retry / DLQ path.
            logger.exception("failed to process s3://%s/%s", bucket, key)
            raise

    return {"statusCode": 200, "body": json.dumps({"processed": processed, "skipped": skipped})}
