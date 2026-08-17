"""Money parsing + receipt integrity validation.

Thermal-receipt OCR output is noisy and uses several conventions at once:

* currency prefixes/suffixes — ``KHR``, ``Riel``, ``៛``, ``$``, ``USD``, ``Rp``
* thousands separators — comma (``4,500``) *or* Khmer period (``96.000``)
* decimal separators — period (``1.95``) *or* dash on some printers (``7,995-22``)

``parse_amount`` normalizes all of these to ``(amount: float, currency: str)``;
``validate_totals`` then cross-checks ``Σ(qty × price)`` against the detected
``TotalValue`` so the API can say *"this receipt adds up"* instead of trusting
raw OCR blindly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Accepted currency labels → ISO-ish code. Lowercase ``riel``/``KHR``/``៛``
#: all map to KHR; dollar variants map to USD.
_CURRENCIES = {
    "KHR": "KHR",
    "RIEL": "KHR",
    "៛": "KHR",
    "US$": "USD",
    "$": "USD",
    "USD": "USD",
    "RP": "IDR",
}

# Longest labels first so "US$" wins over "$" and "RIEL" over "R".
_CURRENCY_TOKENS = sorted(_CURRENCIES, key=len, reverse=True)
_CURRENCY_ALT = "|".join(re.escape(t) for t in _CURRENCY_TOKENS)
_PREFIX_RE = re.compile(rf"^\s*({_CURRENCY_ALT})\s*", re.IGNORECASE)
_SUFFIX_RE = re.compile(rf"\s*({_CURRENCY_ALT})\s*$", re.IGNORECASE)

#: Everything a number may contain after currency stripping.
_NUMBER_CHARS = set("0123456789.,- ")

#: Amounts with no currency are assumed to be Khmer Riel (the platform's home
#: currency) — used only for reporting, not for numeric comparison.
DEFAULT_CURRENCY = "KHR"

#: Default accepted drift between Σ line totals and TotalValue. Whole-Riel
#: rounding on each line can shift the sum by a few units.
DEFAULT_TOLERANCE = 1.0


@dataclass(frozen=True)
class ParsedAmount:
    """A normalized money value: ``7,995-22`` → amount=7995.22."""

    amount: float
    currency: str | None
    raw: str


def _extract_currency(text: str) -> tuple[str, str | None]:
    """Strip a leading/trailing currency label; return (clean, currency_code)."""
    match = _PREFIX_RE.match(text)
    if match:
        return text[match.end() :].strip(), _CURRENCIES[match.group(1).upper()]
    match = _SUFFIX_RE.search(text)
    if match:
        return text[: match.start()].strip(), _CURRENCIES[match.group(1).upper()]
    return text, None


def _normalize_decimal(text: str) -> float | None:
    """Convert a raw numeric string to float, handling receipt conventions."""
    text = text.replace(" ", "")
    if not text or any(c not in _NUMBER_CHARS for c in text):
        return None

    # Dash is the decimal separator on many thermal printers ("7,995-22").
    if "-" in text:
        whole, _, frac = text.rpartition("-")
        if not frac:
            text = whole  # trailing junk like "7,995-" → treat as "7,995"
        elif frac.isdigit() and whole and all(c.isdigit() or c in ".," for c in whole):
            text = f"{whole}.{frac}"
        else:
            return None

    # Both separators present → the last one is decimal, the other thousands.
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")

    # Single separator → 3 digits after it means thousands ("96.000", "4,500").
    elif "," in text:
        text = (
            text.replace(",", "")
            if len(text.rsplit(",", 1)[1]) == 3
            else text.replace(",", ".")
        )
    elif "." in text:
        if len(text.rsplit(".", 1)[1]) == 3:
            text = text.replace(".", "")

    try:
        return float(text)
    except ValueError:
        return None


def parse_amount(raw: str | None) -> ParsedAmount | None:
    """Parse an OCR'd money value into a normalized amount + currency.

    Returns ``None`` when the text is not a recognizable amount (e.g. a unit
    like ``1 ចានគូច``, an empty string, or pure OCR junk).
    """
    if not raw or not raw.strip():
        return None
    text, currency = _extract_currency(raw.strip())
    if not text:
        return None
    amount = _normalize_decimal(text)
    if amount is None:
        return None
    return ParsedAmount(amount=amount, currency=currency, raw=raw.strip())


def looks_like_amount(text: str) -> bool:
    """True when text is a money amount (e.g. '4,000', 'KHR 96.000', '1.95').

    Rejects values with non-currency letters such as '1 ចានគូច' (a unit, not
    a price).
    """
    return parse_amount(text) is not None


def parse_quantity(raw: str | None) -> float | None:
    """Parse an OCR'd quantity (``2``, ``1.5``, ``3,5``) → float, else None."""
    if not raw or not raw.strip():
        return None
    text = raw.strip().replace(",", ".")
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        try:
            return float(text)
        except ValueError:
            return None
    return None


def validate_totals(
    total: float | None,
    line_totals: list[float | None],
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[bool | None, float | None, list[str]]:
    """Cross-check TotalValue against the sum of line totals.

    Returns ``(matches, sum_of_lines, warnings)``.

    * ``matches`` is ``True`` when |Σ − total| ≤ tolerance, ``False`` when it
      doesn't, and ``None`` when either side is uncomputable.
    * ``warnings`` explains why the check couldn't run or why it failed.
    """
    warnings: list[str] = []
    computed = [t for t in line_totals if t is not None]
    line_sum = round(sum(computed), 2) if computed else None

    if total is None:
        return None, line_sum, ["total_value is missing or unparseable"]
    if not computed:
        return None, line_sum, ["no line items with a computable qty × price total"]
    if line_sum is None:
        return None, None, ["line item sum is uncomputable"]

    if abs(line_sum - total) <= tolerance:
        return True, line_sum, warnings

    warnings.append(
        f"Σ line totals ({line_sum:g}) ≠ total_value ({total:g}) "
        f"(diff {line_sum - total:+.2f})"
    )
    return False, line_sum, warnings
