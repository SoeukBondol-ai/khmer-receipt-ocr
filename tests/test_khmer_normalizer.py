"""Unit tests for Khmer Unicode Normalization, text sanitization, and Khmer numeral parsing."""

from app.services.amounts import parse_amount, parse_quantity
from app.services.khmer_normalizer import (
    clean_ocr_text,
    khmer_digits_to_arabic,
    normalize_khmer_unicode,
)


def test_normalize_khmer_unicode_strips_invisible_characters():
    # String containing Zero Width Space (\u200B) and BOM (\uFEFF)
    raw = "កាហ្វេ\u200Bទឹកដោះគោ\uFEFFពិសេស"
    normalized = normalize_khmer_unicode(raw)
    assert "\u200B" not in normalized
    assert "\uFEFF" not in normalized
    assert normalized == "កាហ្វេទឹកដោះគោពិសេស"


def test_normalize_khmer_unicode_whitespace_handling():
    raw = "  តែបៃតង \u00A0  ទឹកដោះគោ  "
    normalized = normalize_khmer_unicode(raw)
    assert normalized == "តែបៃតង ទឹកដោះគោ"


def test_khmer_digits_to_arabic():
    assert khmer_digits_to_arabic("១២៣៤៥៦៧៨៩០") == "1234567890"
    assert khmer_digits_to_arabic("តម្លៃ ៤,៥០០ ៛") == "តម្លៃ 4,500 ៛"
    assert khmer_digits_to_arabic("ចំនួន ២.៥") == "ចំនួន 2.5"
    assert khmer_digits_to_arabic(None) == ""


def test_clean_ocr_text():
    raw = "\x00កាហ្វេទឹកកក\u200C\x1f"
    cleaned = clean_ocr_text(raw)
    assert cleaned == "កាហ្វេទឹកកក"


def test_parse_amount_khmer_numerals():
    # Test Khmer digits in money amounts
    cases = [
        ("៤,៥០០ ៛", 4500.0, "KHR"),
        ("៤០០០", 4000.0, None),
        ("១.៩៥ $", 1.95, "USD"),
        ("KHR ៩៦.០០០", 96000.0, "KHR"),
        ("US$ ១០.២៥", 10.25, "USD"),
    ]
    for raw, expected_amount, expected_currency in cases:
        parsed = parse_amount(raw)
        assert parsed is not None, f"expected parseable: {raw!r}"
        assert parsed.amount == expected_amount
        assert parsed.currency == expected_currency


def test_parse_quantity_khmer_numerals():
    assert parse_quantity("២") == 2.0
    assert parse_quantity("១.៥") == 1.5
    assert parse_quantity("៣,៥") == 3.5
