from __future__ import annotations

import re
import unicodedata

# Invisible formatting characters to strip
_INVISIBLE_CHARS_RE = re.compile(r"[\u200B\u200C\u200D\uFEFF\u00AD]")

# Khmer digits to standard Arabic digits
KHMER_DIGITS_MAP = {
    "០": "0",
    "១": "1",
    "២": "2",
    "៣": "3",
    "៤": "4",
    "៥": "5",
    "៦": "6",
    "៧": "7",
    "៨": "8",
    "៩": "9",
}

_KHMER_DIGITS_RE = re.compile(r"[០-៩]")


def normalize_khmer_unicode(text: str | None) -> str:
    """Normalize Khmer text to canonical Unicode NFC and clean typographic noise."""
    if not text:
        return ""

    # 1. Unicode NFC canonical decomposition/composition
    text = unicodedata.normalize("NFC", text)

    # 2. Strip invisible formatting characters
    text = _INVISIBLE_CHARS_RE.sub("", text)

    # 3. Collapse multiple whitespace and normalize non-breaking spaces
    text = text.replace("\u00A0", " ")
    text = re.sub(r"[ \t]+", " ", text)

    # 4. Remove duplicate coeng marks (\u17D2\u17D2 -> \u17D2)
    text = re.sub(r"\u17D2{2,}", "\u17D2", text)

    return text.strip()


def khmer_digits_to_arabic(text: str | None) -> str:
    """Convert Khmer numerals (០-៩) to standard Arabic digits (0-9)."""
    if not text:
        return ""
    return _KHMER_DIGITS_RE.sub(lambda m: KHMER_DIGITS_MAP.get(m.group(0), m.group(0)), text)


def clean_ocr_text(text: str | None) -> str:
    """Complete cleaning pipeline for raw OCR output lines."""
    if not text:
        return ""
    # Normalize Unicode
    normalized = normalize_khmer_unicode(text)
    # Strip any trailing control characters
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", normalized).strip()
