"""Unit tests for the Lambda handler (fake AWS clients, no network)."""
from __future__ import annotations

import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_lambda():
    spec = importlib.util.spec_from_file_location(
        "lambda_function", ROOT / "infrastructure" / "lambda_function.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeS3:
    def __init__(self, metadata):
        self.metadata = metadata
        self.head_calls = []

    def head_object(self, Bucket, Key):
        self.head_calls.append((Bucket, Key))
        return {"Metadata": self.metadata, "ContentLength": 12345}


class FakeTable:
    def __init__(self):
        self.items = []

    def put_item(self, Item):
        self.items.append(Item)


class FakeDynamoDB:
    def __init__(self):
        self.table = FakeTable()
        self.table_names = []

    def Table(self, name):
        self.table_names.append(name)
        return self.table


class FakeSNS:
    def __init__(self):
        self.published = []

    def publish(self, **kwargs):
        self.published.append(kwargs)
        return {"MessageId": "msg-1"}


class FakeResponse:
    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


METADATA = {
    "inspection_id": "20261222T120000-abc123",
    "part_id": "bracket-07",
    "timestamp": "2026-12-22T12:00:00+00:00",
    "status": "FAIL",
    "defect_type": "dimensional+surface",
    "measured_mm": "20.09x12.09",
    "width_mm": "20.0860",
    "height_mm": "12.0910",
    "area_mm2": "242.8400",
    "anomaly_score": "0.9100",
    "pixels_per_mm": "9.9800",
    "reasons": "width 20.09 mm outside 40.00 +/- 0.50 mm; surface anomaly score 0.910 >= 0.500",
}


def s3_event(key="defects/2026/12/22/bracket-07/20261222T120000-abc123.jpg", bucket="metrology-defect-captures-me"):
    return {
        "Records": [
            {
                "eventTime": "2026-12-22T12:00:01Z",
                "s3": {"bucket": {"name": bucket}, "object": {"key": key}},
            }
        ]
    }


@pytest.fixture()
def lambda_env(monkeypatch):
    module = load_lambda()
    fake_s3 = FakeS3(dict(METADATA))
    fake_ddb = FakeDynamoDB()
    fake_sns = FakeSNS()
    module._s3 = fake_s3
    module._dynamodb = fake_ddb
    module._sns = fake_sns
    monkeypatch.setenv("TABLE_NAME", "InspectionTelemetry")
    monkeypatch.setenv("SNS_TOPIC_ARN", "arn:aws:sns:us-east-1:123456789012:visual-metrology-defect-alerts")
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    return module, fake_s3, fake_ddb, fake_sns


def test_handler_writes_structured_record(lambda_env):
    module, fake_s3, fake_ddb, fake_sns = lambda_env
    result = module.handler(s3_event())

    assert result["statusCode"] == 200
    assert json.loads(result["body"]) == {"processed": 1, "skipped": 0}
    assert fake_ddb.table_names == ["InspectionTelemetry"]
    assert len(fake_ddb.table.items) == 1

    item = fake_ddb.table.items[0]
    # Table keys: part_id (partition) + timestamp (sort)
    assert item["part_id"] == "bracket-07"
    assert item["timestamp"] == "2026-12-22T12:00:00+00:00"
    assert item["inspection_id"] == "20261222T120000-abc123"
    assert item["status"] == "FAIL"
    assert item["defect_type"] == "dimensional+surface"
    assert item["measured_mm"] == "20.09x12.09"
    assert item["anomaly_score"] == Decimal("0.9100")
    assert item["measurements_mm"] == {
        "width": Decimal("20.0860"),
        "height": Decimal("12.0910"),
        "area": Decimal("242.8400"),
    }
    assert item["pixels_per_mm"] == Decimal("9.9800")
    assert item["reasons"] == [
        "width 20.09 mm outside 40.00 +/- 0.50 mm",
        "surface anomaly score 0.910 >= 0.500",
    ]
    assert item["image_bucket"] == "metrology-defect-captures-me"
    assert item["image_key"].startswith("defects/2026/12/22/bracket-07/")
    assert item["image_bytes"] == 12345
    assert "recorded_at" in item
    # DynamoDB rejects None and empty strings.
    for value in item.values():
        assert value is not None and value != ""


def test_handler_publishes_sns_alert(lambda_env):
    module, _, _, fake_sns = lambda_env
    module.handler(s3_event())

    assert len(fake_sns.published) == 1
    call = fake_sns.published[0]
    assert call["TopicArn"].endswith("visual-metrology-defect-alerts")
    assert call["Subject"] == "Defect detected: bracket-07"
    message = json.loads(call["Message"])
    assert message["event"] == "defect_detected"
    assert message["part_id"] == "bracket-07"
    assert message["defect_type"] == "dimensional+surface"
    assert message["measured_mm"] == "20.09x12.09"
    assert message["image"].startswith("s3://metrology-defect-captures-me/defects/")


def test_handler_posts_slack_webhook(lambda_env, monkeypatch):
    module, _, _, fake_sns = lambda_env
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T/B/X")
    posted = []

    def fake_urlopen(request, timeout=None):
        posted.append(
            {
                "url": request.full_url,
                "body": json.loads(request.data.decode("utf-8")),
                "content_type": request.get_header("Content-type"),
            }
        )
        return FakeResponse(200)

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    module.handler(s3_event())

    assert len(posted) == 1
    assert posted[0]["url"] == "https://hooks.slack.com/services/T/B/X"
    assert "bracket-07" in posted[0]["body"]["text"]
    assert "20.09x12.09" in posted[0]["body"]["text"]
    # SNS is still sent when both channels are configured.
    assert len(fake_sns.published) == 1


def test_handler_without_alert_channels_still_records(lambda_env, monkeypatch):
    module, _, fake_ddb, fake_sns = lambda_env
    monkeypatch.delenv("SNS_TOPIC_ARN", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    result = module.handler(s3_event())
    assert result["statusCode"] == 200
    assert len(fake_ddb.table.items) == 1
    assert fake_sns.published == []


def test_handler_skips_keys_outside_defect_prefix(lambda_env):
    module, fake_s3, fake_ddb, fake_sns = lambda_env
    result = module.handler(s3_event(key="samples/good-part.jpg"))
    assert json.loads(result["body"]) == {"processed": 0, "skipped": 1}
    assert fake_s3.head_calls == []
    assert fake_ddb.table.items == []
    assert fake_sns.published == []


def test_handler_skips_non_images(lambda_env):
    module, fake_s3, fake_ddb, _ = lambda_env
    result = module.handler(s3_event(key="defects/2026/12/22/part/notes.txt"))
    assert json.loads(result["body"]) == {"processed": 0, "skipped": 1}
    assert fake_ddb.table.items == []


def test_handler_decodes_url_encoded_keys(lambda_env):
    module, fake_s3, fake_ddb, _ = lambda_env
    module.handler(s3_event(key="defects/2026/12/22/part+one/abc.jpg"))
    assert fake_s3.head_calls[0][1] == "defects/2026/12/22/part one/abc.jpg"
    assert fake_ddb.table.items[0]["image_key"] == "defects/2026/12/22/part one/abc.jpg"


def test_handler_raises_when_dynamodb_fails(lambda_env):
    module, _, fake_ddb, _ = lambda_env

    def broken_put_item(Item):
        raise RuntimeError("throttled")

    fake_ddb.table.put_item = broken_put_item
    with pytest.raises(RuntimeError):
        module.handler(s3_event())


def test_handler_sns_failure_does_not_block_record(lambda_env):
    module, _, fake_ddb, fake_sns = lambda_env

    def broken_publish(**kwargs):
        raise RuntimeError("sns down")

    fake_sns.publish = broken_publish
    result = module.handler(s3_event())
    assert result["statusCode"] == 200
    assert len(fake_ddb.table.items) == 1


def test_handler_defaults_table_name_when_env_missing(lambda_env, monkeypatch):
    module, _, fake_ddb, _ = lambda_env
    monkeypatch.delenv("TABLE_NAME", raising=False)
    module.handler(s3_event())
    assert fake_ddb.table_names == ["InspectionTelemetry"]
