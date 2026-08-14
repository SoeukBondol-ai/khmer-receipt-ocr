"""Unified receipt analysis endpoint — one call, full result.

``POST /api/v1/analyze`` accepts a receipt/invoice image (JPEG or PNG) and
returns the extracted fields directly, using the trained YOLOv11 model +
per-field OCR.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.deps import get_receipt_analyzer, get_settings_from_app
from app.core.config import Settings
from app.core.exceptions import bad_request, service_unavailable
from app.schemas.receipt import ReceiptAnalysisResponse
from app.services.receipt_analyzer import ReceiptAnalyzer

router = APIRouter(tags=["analyze"])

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
    settings: Settings = Depends(get_settings_from_app),
    analyzer: ReceiptAnalyzer = Depends(get_receipt_analyzer),
) -> ReceiptAnalysisResponse:
    """Analyze a receipt/invoice image in a single request.

    Runs YOLO detection, crops each detected field, OCRs it, and returns the
    structured result (invoice number, total, line items) plus the raw
    detections.
    """
    extension = _resolve_extension(file.content_type, file.filename)

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)

    try:
        if tmp_path.stat().st_size > settings.max_upload_bytes:
            raise bad_request(
                f"File exceeds the {settings.max_upload_mb}MB upload limit"
            )
        return analyzer.analyze(tmp_path)
    except FileNotFoundError as exc:
        raise service_unavailable(f"Model or OCR is unavailable: {exc}") from exc
    except Exception as exc:
        raise service_unavailable(f"Analysis failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
