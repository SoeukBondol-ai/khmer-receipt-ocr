"""Tests for receipt date parsing/normalization (dates.py)."""

from app.services.dates import date_iso, is_date_like, parse_date


def test_date_iso_common_receipt_formats():
    cases = [
        ("20/03/2019", "2019-03-20"),  # dd/mm/yyyy
        ("20/03/2019 13.08", "2019-03-20"),  # with timestamp
        ("06-11-2022 8:50 PM", "2022-11-06"),  # day first (Cambodian)
        ("03/20/2019", "2019-03-20"),  # mm/dd fallback when dd/mm impossible
        ("20.03.2019", "2019-03-20"),  # dot separators
        ("20/03/19", "2019-03-20"),  # two-digit year
        ("2019-03-20", "2019-03-20"),  # ISO order
        ("DATE: 15/01/2024", "2024-01-15"),  # embedded in text
        # OCR noise after the year is tolerated: "20/03/20191" → 20/03/2019
        ("20/03/20191 CenaralKuet", "2019-03-20"),
        ("15/01/2024xyz", "2024-01-15"),
    ]
    for raw, expected in cases:
        assert date_iso(raw) == expected, f"{raw!r} → {date_iso(raw)}"


def test_date_iso_rejects_non_dates():
    for raw in [None, "", "  ", "abc", "13.08", "4500", "RC190320/054", "1 ចានគូច"]:
        assert date_iso(raw) is None, f"expected None for {raw!r}"


def test_date_iso_rejects_impossible_dates():
    assert date_iso("40/03/2019") is None  # day 40
    assert date_iso("20/13/2019") is None  # month 13
    assert date_iso("29/02/2019") is None  # not a leap year
    assert date_iso("29/02/2020") == "2020-02-29"  # leap year works


def test_parse_date_returns_date_object():
    parsed = parse_date("20/03/2019")
    assert parsed is not None
    assert parsed.year == 2019
    assert parsed.month == 3
    assert parsed.day == 20


def test_is_date_like():
    assert is_date_like("20/03/2019 13.08")
    assert is_date_like("06-11-2022 8:50 PM")
    assert not is_date_like("RC190320/054")
    assert not is_date_like("")
    assert not is_date_like(None)
