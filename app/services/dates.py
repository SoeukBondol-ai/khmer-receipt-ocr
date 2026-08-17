"""Date parsing/normalization for receipt OCR output.

Thermal receipts print dates in several shapes, usually with a timestamp
attached: ``20/03/2019 13.08``, ``06-11-2022 8:50 PM``, ``2019-03-20``. This
module extracts and validates the date and normalizes it to ISO 8601
(``YYYY-MM-DD``), preferring Day/Month/Year — the Cambodian convention — when
both interpretations are possible.
"""

from __future__ import annotations

import re
from datetime import date

#: Matches day/month/year groups with `/`, `-`, or `.` separators. The year
#: group is greedy-but-unbounded on the right so OCR noise glued to the year
#: (e.g. "20/03/20191" → "20/03/2019") is tolerated; a sanity range check in
#: ``parse_date`` rejects nonsense years like 3456.
_DAY_FIRST_PATTERN = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})")

#: ISO order (year first): ``2019-03-20``.
_ISO_PATTERN = re.compile(r"\b(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})")

#: A date/time-looking value (e.g. ``20/03/2019 13.08``). Used to reject
#: dates from the InvoiceNumber slot — a timestamp is not an invoice number.
DATE_LIKE_RE = re.compile(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}")


def is_date_like(text: str) -> bool:
    """True when the text contains a date-shaped value."""
    return bool(DATE_LIKE_RE.search(text or ""))


def _make_date(day: int, month: int, year: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(text: str | None) -> date | None:
    """First valid date found in the text, or None.

    Day-first (dd/mm/yyyy) is preferred; month-first is tried when the
    day-first reading is impossible (e.g. ``03/20/2019``).
    """
    if not text:
        return None

    for match in _ISO_PATTERN.finditer(text):
        year, month, day = (int(g) for g in match.groups())
        parsed = _make_date(day, month, year)
        if parsed is not None:
            return parsed

    for match in _DAY_FIRST_PATTERN.finditer(text):
        first, second, year_part = (int(g) for g in match.groups())
        year = year_part + 2000 if year_part < 100 else year_part
        if not 1900 <= year <= 2100:
            continue  # OCR junk like "1/2/34567" is not a receipt date
        parsed = _make_date(first, second, year)  # dd/mm
        if parsed is None:
            parsed = _make_date(second, first, year)  # mm/dd fallback
        if parsed is not None:
            return parsed
    return None


def date_iso(text: str | None) -> str | None:
    """Normalized ISO date (``YYYY-MM-DD``) from the text, or None."""
    parsed = parse_date(text)
    return parsed.isoformat() if parsed is not None else None
