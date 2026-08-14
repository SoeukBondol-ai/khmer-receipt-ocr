from functools import lru_cache

from fastapi import Request

from app.core.config import Settings
from app.services.receipt_analyzer import ReceiptAnalyzer


def get_settings_from_app(request: Request) -> Settings:
    return request.app.state.settings


def get_receipt_analyzer(request: Request) -> ReceiptAnalyzer:
    """Return a cached ReceiptAnalyzer (YOLO model loads once, then reused)."""
    settings = get_settings_from_app(request)
    return _build_receipt_analyzer(
        str(settings.yolo_model_path),
        settings.yolo_confidence_threshold,
        settings.nextspell_username,
        settings.nextspell_secret_key,
        settings.tesseract_lang,
        settings.tesseract_cmd,
    )


@lru_cache(maxsize=1)
def _build_receipt_analyzer(
    model_path: str,
    confidence_threshold: float,
    nextspell_username: str,
    nextspell_secret_key: str,
    tesseract_lang: str,
    tesseract_cmd: str,
) -> ReceiptAnalyzer:
    """Build the analyzer once and cache it (avoids reloading YOLO per request)."""
    return ReceiptAnalyzer(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        nextspell_username=nextspell_username,
        nextspell_secret_key=nextspell_secret_key,
        tesseract_lang=tesseract_lang,
        tesseract_cmd=tesseract_cmd,
    )
