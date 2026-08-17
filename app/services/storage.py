"""Bucket storage for analyzed receipts (S3-compatible: AWS, GCS, MinIO, R2).

Every analyzed receipt produces a *paired* set of artifacts that share one
``receipt_id``, so the annotated image and its JSON always "attach" to each
other:

    <prefix>/<receipt_id>/annotated.jpg   bounding boxes drawn on the image
    <prefix>/<receipt_id>/result.json     the full analysis response

The JSON embeds the image's object key/URL, so either artifact can find its
partner without a database. Uses boto3 lazily — if boto3 is not installed or
``bucket_name`` is empty, the service is ``enabled=False`` and uploads are a
no-op (the API keeps working, files just aren't persisted remotely).
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PREFIX = "e-invoice"
DEFAULT_REGION = "us-east-1"


@dataclass(frozen=True)
class BucketStorage:
    """S3-compatible uploader. Construct with empty ``bucket_name`` to disable."""

    bucket_name: str = ""
    region: str | None = None
    endpoint_url: str | None = None
    prefix: str = DEFAULT_PREFIX

    @property
    def enabled(self) -> bool:
        return bool(self.bucket_name)

    def artifact_keys(self, receipt_id: str) -> dict[str, str]:
        """Object keys for the paired artifacts of one receipt."""
        base = f"{self.prefix.rstrip('/')}/{receipt_id}"
        return {
            "annotated_image_key": f"{base}/annotated.jpg",
            "json_key": f"{base}/result.json",
        }

    def public_url(self, key: str) -> str | None:
        """Best-effort public URL — None when the bucket is private."""
        if not self.bucket_name:
            return None
        if self.endpoint_url:  # MinIO / R2 / GCS-HMAC style endpoint
            return f"{self.endpoint_url.rstrip('/')}/{self.bucket_name}/{key}"
        return (
            f"https://{self.bucket_name}.s3."
            f"{self.region or DEFAULT_REGION}.amazonaws.com/{key}"
        )

    def build_artifacts(self, receipt_id: str) -> dict[str, str | None]:
        """The artifacts map embedded in the response (before/after upload)."""
        keys = self.artifact_keys(receipt_id)
        return {
            "annotated_image_key": keys["annotated_image_key"],
            "annotated_image_url": self.public_url(keys["annotated_image_key"]),
            "json_key": keys["json_key"],
            "json_url": self.public_url(keys["json_key"]),
        }

    def upload_artifacts(
        self,
        receipt_id: str,
        annotated_jpeg: bytes,
        result_json: bytes,
    ) -> dict[str, str | None]:
        """Upload annotated image + result JSON under the receipt_id prefix.

        Returns the artifacts map on success, or ``{"error": ...}`` on
        failure (callers should never fail the whole request over storage).
        """
        if not self.enabled:
            return {"error": "bucket storage is not configured"}

        try:
            import boto3
        except ImportError:
            return {"error": "boto3 is not installed (`uv add boto3`)"}

        client = boto3.client(
            "s3",
            region_name=self.region,
            endpoint_url=self.endpoint_url,  # None → real AWS; set for GCS/MinIO/R2
        )
        keys = self.artifact_keys(receipt_id)
        try:
            client.put_object(
                Bucket=self.bucket_name,
                Key=keys["annotated_image_key"],
                Body=annotated_jpeg,
                ContentType="image/jpeg",
            )
            client.put_object(
                Bucket=self.bucket_name,
                Key=keys["json_key"],
                Body=result_json,
                ContentType="application/json",
            )
        except Exception as exc:  # noqa: BLE001 — never crash the API over storage
            return {"error": f"upload failed: {exc}"}

        return self.build_artifacts(receipt_id)
