"""Tests for bucket storage helpers (no boto3 / no network needed)."""

from app.services.storage import BucketStorage


def test_storage_disabled_without_bucket():
    storage = BucketStorage()
    assert storage.enabled is False
    # No boto3 import happens for a disabled upload → returns an error map.
    result = storage.upload_artifacts("abc123", b"jpeg", b"json")
    assert "error" in result


def test_artifact_keys_shared_prefix():
    storage = BucketStorage(bucket_name="my-bucket")
    keys = storage.artifact_keys("abc123")
    assert keys == {
        "annotated_image_key": "e-invoice/abc123/annotated.jpg",
        "json_key": "e-invoice/abc123/result.json",
    }


def test_artifact_keys_custom_prefix():
    storage = BucketStorage(bucket_name="b", prefix="receipts/")
    keys = storage.artifact_keys("xyz")
    assert keys["json_key"] == "receipts/xyz/result.json"


def test_public_url_aws_style():
    storage = BucketStorage(bucket_name="my-bucket", region="ap-southeast-1")
    url = storage.public_url("e-invoice/abc123/annotated.jpg")
    assert url == (
        "https://my-bucket.s3.ap-southeast-1.amazonaws.com/"
        "e-invoice/abc123/annotated.jpg"
    )


def test_public_url_endpoint_style():
    storage = BucketStorage(
        bucket_name="my-bucket",
        endpoint_url="https://storage.googleapis.com",
    )
    url = storage.public_url("e-invoice/abc123/result.json")
    assert url == (
        "https://storage.googleapis.com/my-bucket/e-invoice/abc123/result.json"
    )


def test_build_artifacts_maps_keys_and_urls():
    storage = BucketStorage(bucket_name="my-bucket")
    artifacts = storage.build_artifacts("abc123")
    assert set(artifacts) == {
        "annotated_image_key",
        "annotated_image_url",
        "json_key",
        "json_url",
    }
    assert artifacts["annotated_image_key"] == "e-invoice/abc123/annotated.jpg"
    assert artifacts["json_key"] == "e-invoice/abc123/result.json"
    assert artifacts["annotated_image_url"] is not None
