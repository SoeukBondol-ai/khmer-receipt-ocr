from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, UploadFile
from PIL import Image

from app.api.deps import (
    get_bucket_storage,
    get_hash_registry,
    get_receipt_analyzer,
    get_settings_from_app,
)
from app.core.config import Settings
from app.core.exceptions import bad_request, service_unavailable
from app.schemas.receipt import ReceiptAnalysisResponse
from app.services.perceptual import HashRegistry, dhash
from app.services.receipt_analyzer import ReceiptAnalyzer
from app.services.storage import BucketStorage

router = APIRouter(tags=["analyze"])

OcrBackend = Literal[
    "hybrid", "kiri", "paddleocr", "nextspell", "easyocr", "darayut"
]

# Image-only for now (PDF support can be re-enabled later if needed).
_IMAGE_CONTENT_TYPES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Content types that don't tell us the format — fall back to the filename.
_GENERIC_CONTENT_TYPES = {"", "application/octet-stream", "binary/octet-stream"}


def _resolve_extension(content_type: str | None, filename: str | None) -> str:
    """Return a safe file extension for an uploaded receipt image."""
    normalized_type = (content_type or "").lower().strip()

    if normalized_type in _IMAGE_CONTENT_TYPES:
        return _IMAGE_CONTENT_TYPES[normalized_type]

    # Only fall back to the filename when the client sent a generic/empty
    # content type. Explicit non-image types (e.g. application/pdf) are
    # rejected outright.
    if normalized_type in _GENERIC_CONTENT_TYPES:
        suffix = Path(filename or "").suffix.lower()
        if suffix in _IMAGE_EXTENSIONS:
            return ".jpg" if suffix == ".jpeg" else suffix

    raise bad_request("Unsupported file type. Upload a JPEG or PNG image.")


@router.post("/analyze", response_model=ReceiptAnalysisResponse)
def analyze_receipt(
    file: UploadFile = File(...),
    ocr_backend: OcrBackend | None = None,
    settings: Settings = Depends(get_settings_from_app),
    analyzer: ReceiptAnalyzer = Depends(get_receipt_analyzer),
    storage: BucketStorage = Depends(get_bucket_storage),
    hash_registry: HashRegistry = Depends(get_hash_registry),
) -> ReceiptAnalysisResponse:
    """Analyze a receipt/invoice image in a single request.

    Runs YOLO detection, crops each detected field, OCRs it, and returns the
    structured result (date, merchant name, invoice number, total, line items,
    totals validation) plus the raw detections. When bucket storage is
    configured, the annotated image + result JSON are also uploaded under the
    response's ``receipt_id`` — storage failures never fail the request.

    Deduplication: the image's perceptual hash is looked up in the registry;
    if the same receipt was uploaded before, ``duplicate_of`` points to the
    earlier ``receipt_id``.
    """
    extension = _resolve_extension(file.content_type, file.filename)
    receipt_id = uuid.uuid4().hex[:16]

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)

    try:
        if tmp_path.stat().st_size > settings.max_upload_bytes:
            raise bad_request(
                f"File exceeds the {settings.max_upload_mb}MB upload limit"
            )

        if storage.enabled:
            response, annotated_jpeg = analyzer.analyze_with_artifacts(
                tmp_path, receipt_id=receipt_id, ocr_backend=ocr_backend
            )
        else:
            response = analyzer.analyze(
                tmp_path, receipt_id=receipt_id, ocr_backend=ocr_backend
            )
            annotated_jpeg = None

        response.receipt_id = receipt_id

        # Deduplication: hash the uploaded image, flag repeats, remember new ones.
        response.image_hash = dhash(Image.open(tmp_path))
        response.duplicate_of = hash_registry.lookup(response.image_hash)
        if response.duplicate_of is None:
            hash_registry.register(response.image_hash, receipt_id)

        if storage.enabled:
            # Record artifact keys/URLs on the response first so the stored
            # result.json is self-describing (image ↔ JSON stay paired).
            response.artifacts = storage.build_artifacts(receipt_id)
            # The processed preview is returned to the interactive UI but is
            # omitted from the stored JSON because the bucket already keeps an
            # image artifact and embedding base64 would needlessly duplicate it.
            result_json = response.model_dump_json(
                exclude={"processed_image_data_url"}
            ).encode("utf-8")
            assert annotated_jpeg is not None
            uploaded = storage.upload_artifacts(receipt_id, annotated_jpeg, result_json)
            if "error" in uploaded:
                response.artifacts = {"error": uploaded["error"]}
            else:
                response.artifacts = uploaded

        return response
    except FileNotFoundError as exc:
        raise service_unavailable(f"Model or OCR is unavailable: {exc}") from exc
    except Exception as exc:
        raise service_unavailable(f"Analysis failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
