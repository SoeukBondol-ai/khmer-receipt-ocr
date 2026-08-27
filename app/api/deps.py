from functools import lru_cache

from fastapi import Request

from app.core.config import Settings
from app.services.perceptual import HashRegistry
from app.services.receipt_analyzer import ReceiptAnalyzer
from app.services.storage import BucketStorage


def get_settings_from_app(request: Request) -> Settings:
    return request.app.state.settings


def get_receipt_analyzer(request: Request) -> ReceiptAnalyzer:
    """Return a cached ReceiptAnalyzer (YOLO model loads once, then reused)."""
    settings = get_settings_from_app(request)
    return _build_receipt_analyzer(
        str(settings.yolo_model_path),
        settings.yolo_confidence_threshold,
        settings.ocr_default_backend,
        str(settings.paddle_model_dir),
        str(settings.paddle_dict_path),
        settings.nextspell_username,
        settings.nextspell_secret_key,
        settings.preprocess_enabled,
        str(settings.training_dir),
        settings.training_enabled,
        settings.low_conf_threshold,
    )


@lru_cache(maxsize=1)
def _build_receipt_analyzer(
    model_path: str,
    confidence_threshold: float,
    default_backend: str,
    paddle_model_dir: str,
    paddle_dict_path: str,
    nextspell_username: str,
    nextspell_secret_key: str,
    preprocess_enabled: bool,
    training_dir: str,
    training_enabled: bool,
    low_conf_threshold: float,
) -> ReceiptAnalyzer:
    """Build the analyzer once and cache it (avoids reloading YOLO per request)."""
    return ReceiptAnalyzer(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        default_backend=default_backend,
        paddle_model_dir=paddle_model_dir,
        paddle_dict_path=paddle_dict_path,
        nextspell_username=nextspell_username,
        nextspell_secret_key=nextspell_secret_key,
        preprocess=preprocess_enabled,
        training_dir=training_dir,
        training_enabled=training_enabled,
        low_conf_threshold=low_conf_threshold,
    )


def get_hash_registry(request: Request) -> HashRegistry:
    """Cached registry of seen receipt hashes (for deduplication)."""
    settings = get_settings_from_app(request)
    return _build_hash_registry(str(settings.hash_index_path), settings.hash_threshold)


@lru_cache(maxsize=1)
def _build_hash_registry(path: str, threshold: int) -> HashRegistry:
    """Build the hash registry once and cache it."""
    return HashRegistry(path=path, threshold=threshold)


def get_bucket_storage(request: Request) -> BucketStorage:
    """Return a cached S3-compatible storage client (disabled when not configured)."""
    settings = get_settings_from_app(request)
    return _build_bucket_storage(
        settings.bucket_name,
        settings.bucket_region,
        settings.bucket_endpoint_url,
        settings.bucket_prefix,
    )


@lru_cache(maxsize=1)
def _build_bucket_storage(
    bucket_name: str,
    bucket_region: str,
    bucket_endpoint_url: str,
    bucket_prefix: str,
) -> BucketStorage:
    """Build the storage client once and cache it."""
    return BucketStorage(
        bucket_name=bucket_name,
        region=bucket_region or None,
        endpoint_url=bucket_endpoint_url or None,
        prefix=bucket_prefix or "e-invoice",
    )
