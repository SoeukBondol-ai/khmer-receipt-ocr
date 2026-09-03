from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone

DEFAULT_PREFIX = "e-invoice"
DEFAULT_REGION = "auto"


@dataclass(frozen=True)
class BucketStorage:
    """S3/R2-compatible uploader. Construct with empty ``bucket_name`` to disable."""

    bucket_name: str = ""
    region: str | None = None
    endpoint_url: str | None = None
    prefix: str = DEFAULT_PREFIX

    @property
    def enabled(self) -> bool:
        return bool(self.bucket_name)

    def _get_base_path(self, receipt_id: str, date_str: str | None = None) -> str:
        """Construct hierarchical folder path for a receipt."""
        p = self.prefix.rstrip("/")
        if date_str:
            return f"{p}/{date_str}/{receipt_id}"
        return f"{p}/{receipt_id}"

    def artifact_keys(
        self, receipt_id: str, date_str: str | None = None
    ) -> dict[str, str]:
        """Object keys for the paired artifacts of one receipt."""
        base = self._get_base_path(receipt_id, date_str)
        return {
            "annotated_image_key": f"{base}/annotated.jpg",
            "json_key": f"{base}/result.json",
        }

    def full_artifact_keys(
        self, receipt_id: str, date_str: str | None = None
    ) -> dict[str, str]:
        """Object keys including original image."""
        base = self._get_base_path(receipt_id, date_str)
        return {
            "original_image_key": f"{base}/original.jpg",
            "annotated_image_key": f"{base}/annotated.jpg",
            "json_key": f"{base}/result.json",
        }

    def public_url(self, key: str) -> str | None:
        """Best-effort URL — None when bucket is private."""
        if not self.bucket_name:
            return None
        if self.endpoint_url:  # Cloudflare R2 / MinIO / GCS-HMAC style endpoint
            return f"{self.endpoint_url.rstrip('/')}/{self.bucket_name}/{key}"
        return (
            f"https://{self.bucket_name}.s3."
            f"{self.region or 'us-east-1'}.amazonaws.com/{key}"
        )

    def build_artifacts(
        self, receipt_id: str, date_str: str | None = None
    ) -> dict[str, str | None]:
        """The artifacts map embedded in the response (before/after upload)."""
        keys = self.artifact_keys(receipt_id, date_str)
        return {
            "annotated_image_key": keys["annotated_image_key"],
            "annotated_image_url": self.public_url(keys["annotated_image_key"]),
            "json_key": keys["json_key"],
            "json_url": self.public_url(keys["json_key"]),
        }

    def _get_s3_client(self):
        """Create boto3 S3 client with credentials from environment."""
        import boto3

        return boto3.client(
            "s3",
            region_name=self.region or "auto",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        )

    def upload_artifacts(
        self,
        receipt_id: str,
        annotated_jpeg: bytes,
        result_json: bytes,
        *,
        original_jpeg: bytes | None = None,
        date_str: str | None = None,
    ) -> dict[str, str | None]:
        """Upload annotated image + result JSON (and optional original) under the receipt folder.

        Returns the artifacts map on success, or ``{"error": ...}`` on failure.
        """
        if not self.enabled:
            return {"error": "bucket storage is not configured"}

        try:
            client = self._get_s3_client()
        except ImportError:
            return {"error": "boto3 is not installed (`uv add boto3`)"}
        except Exception as exc:
            return {"error": f"s3 client creation failed: {exc}"}

        full_keys = self.full_artifact_keys(receipt_id, date_str)
        try:
            # 1. Upload original photo if provided
            if original_jpeg:
                client.put_object(
                    Bucket=self.bucket_name,
                    Key=full_keys["original_image_key"],
                    Body=original_jpeg,
                    ContentType="image/jpeg",
                )

            # 2. Upload annotated photo
            client.put_object(
                Bucket=self.bucket_name,
                Key=full_keys["annotated_image_key"],
                Body=annotated_jpeg,
                ContentType="image/jpeg",
            )

            # 3. Upload structured JSON
            client.put_object(
                Bucket=self.bucket_name,
                Key=full_keys["json_key"],
                Body=result_json,
                ContentType="application/json",
            )
        except Exception as exc:
            return {"error": f"upload failed: {exc}"}

        return self.build_artifacts(receipt_id, date_str)
