"""Tests for money parsing + receipt integrity validation (amounts.py).

No model/OCR needed — pure unit tests on the normalization logic.
"""

from app.services.amounts import (
    parse_amount,
    parse_quantity,
    validate_totals,
)


def test_parse_amount_common_receipt_formats():
    cases = [
        # (raw OCR text, expected amount, expected currency)
        ("4500", 4500.0, None),
        ("4,000", 4000.0, None),
        ("4,500", 4500.0, None),
        ("1.95", 1.95, None),
        ("1,500.50", 1500.50, None),  # comma thousands, period decimal
        ("1.500,50", 1500.50, None),  # European style
        ("96.000", 96000.0, None),  # Khmer period = thousands separator
        ("7,995-22", 7995.22, None),  # dash decimal separator on printers
        ("995-22", 995.22, None),
        ("7,995-", 7995.0, None),  # trailing dash junk is tolerated
        ("4,50", 4.5, None),  # single comma with 1-2 digits → decimal
        ("KHR 96.000", 96000.0, "KHR"),
        ("RIEL 4,500", 4500.0, "KHR"),
        ("៛ 5,000", 5000.0, "KHR"),
        ("$2.50", 2.50, "USD"),
        ("US$ 10.25", 10.25, "USD"),
        ("USD 8", 8.0, "USD"),
        ("Rp 25,000", 25000.0, "IDR"),
        ("4500 KHR", 4500.0, "KHR"),  # suffix currency
        ("2,000 Riel", 2000.0, "KHR"),
    ]
    for raw, expected_amount, expected_currency in cases:
        parsed = parse_amount(raw)
        assert parsed is not None, f"expected parseable: {raw!r}"
        assert parsed.amount == expected_amount, (
            f"{raw!r}: amount {parsed.amount} != {expected_amount}"
        )
        assert parsed.currency == expected_currency, (
            f"{raw!r}: currency {parsed.currency} != {expected_currency}"
        )


def test_parse_amount_rejects_non_amounts():
    for raw in [None, "", "  ", "abc", "1 ចានគូច", "7,995-22x", "12-34-56"]:
        assert parse_amount(raw) is None, f"expected None for {raw!r}"


def test_parse_quantity():
    assert parse_quantity("2") == 2.0
    assert parse_quantity("1.5") == 1.5
    assert parse_quantity("3,5") == 3.5
    assert parse_quantity("0") == 0.0
    for raw in [None, "", "x2", "two", "1/2", "2 3"]:
        assert parse_quantity(raw) is None, f"expected None for {raw!r}"


def test_validate_totals_matches():
    matches, line_sum, warnings = validate_totals(7995.22, [7995.22])
    assert matches is True
    assert line_sum == 7995.22
    assert warnings == []


def test_validate_totals_matches_whole_riel_rounding():
    # Each line rounded to whole Riel can drift the sum by a few units.
    matches, _, warnings = validate_totals(20000.0, [5000.0, 5000.0, 10001.0])
    assert matches is True
    assert warnings == []


def test_validate_totals_mismatch_reports_diff():
    matches, line_sum, warnings = validate_totals(100.0, [50.0, 30.0])
    assert matches is False
    assert line_sum == 80.0
    assert any("≠" in w for w in warnings)


def test_validate_totals_unknown_when_total_missing():
    matches, line_sum, warnings = validate_totals(None, [10.0, 20.0])
    assert matches is None
    assert line_sum == 30.0
    assert any("total_value" in w for w in warnings)


def test_validate_totals_unknown_when_no_computable_lines():
    matches, line_sum, warnings = validate_totals(50.0, [None, None])
    assert matches is None
    assert line_sum is None
    assert any("no line items" in w for w in warnings)


def test_validate_totals_unknown_when_any_line_is_incomplete():
    matches, line_sum, warnings = validate_totals(100.0, [40.0, None, 30.0])

    assert matches is None
    assert line_sum == 70.0
    assert any("incomplete" in w for w in warnings)


def test_validate_totals_custom_tolerance():
    matches, _, _ = validate_totals(100.0, [100.6], tolerance=1.0)
    assert matches is True
    matches, _, _ = validate_totals(100.0, [101.6], tolerance=1.0)
    assert matches is False
