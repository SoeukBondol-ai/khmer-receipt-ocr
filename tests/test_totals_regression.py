"""Regression tests for totals validation with and without explicit quantities."""

from pathlib import Path

from app.pipeline.base import PipelineContext
from app.pipeline.stages.spatial_table import SpatialTableStage
from app.pipeline.stages.totals_validation import TotalsValidationStage
from app.schemas.receipt import ReceiptDetection, ReceiptField


def _make_detections(*rows: tuple) -> list[ReceiptDetection]:
    """Each row: (class_name, text, x0, y0, x1, y1)."""
    dets = []
    for i, (class_name, text, x0, y0, x1, y1) in enumerate(rows):
        class_id = {"Item": 2, "Price": 4, "Quantity": 5}[class_name]
        dets.append(
            ReceiptDetection(
                class_name=class_name,
                class_id=class_id,
                confidence=0.9,
                bbox=[float(x0), float(y0), float(x1), float(y1)],
                text=text,
            )
        )
    return dets


def test_totals_match_exact():
    """Line items sum exactly to total — match must be True."""
    detections = _make_detections(
        ("Item", "Ice Coffee", 10, 10, 100, 30),
        ("Quantity", "1", 120, 10, 140, 30),
        ("Price", "2.50", 160, 10, 200, 30),
        ("Item", "Green Tea", 10, 50, 100, 70),
        ("Quantity", "2", 120, 50, 140, 70),
        ("Price", "1.25", 160, 50, 200, 70),
        # 2.50*1 + 1.25*2 = 5.00
    )

    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = detections

    spatial = SpatialTableStage()
    ctx = spatial.process(ctx)

    ctx.total_value = ReceiptField(value="5.00")
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.total_value == 5.00
    assert ctx.totals.sum_line_items == 5.00
    assert ctx.totals.matches is True
    assert ctx.totals.warnings == []


def test_totals_match_no_quantity_defaults_to_one():
    """When Quantity is missing, each item defaults to qty=1."""
    detections = _make_detections(
        ("Item", "Rice", 10, 10, 100, 30),
        ("Price", "4000", 160, 10, 200, 30),
        ("Item", "Fish", 10, 50, 100, 70),
        ("Price", "6000", 160, 50, 200, 70),
        # 4000*1 + 6000*1 = 10000
    )

    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = detections

    spatial = SpatialTableStage()
    ctx = spatial.process(ctx)

    assert len(ctx.line_items) == 2
    assert ctx.line_items[0].line_total == 4000.0
    assert ctx.line_items[1].line_total == 6000.0

    ctx.total_value = ReceiptField(value="10000")
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.matches is True


def test_totals_mismatch():
    """Line sum ≠ total → match must be False."""
    detections = _make_detections(
        ("Item", "A", 10, 10, 100, 30),
        ("Quantity", "3", 120, 10, 140, 30),
        ("Price", "3000", 160, 10, 200, 30),
        # 3000*3 = 9000, total claims 8000
    )

    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = detections

    spatial = SpatialTableStage()
    ctx = spatial.process(ctx)

    ctx.total_value = ReceiptField(value="8000")
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.matches is False
    assert any("≠" in w for w in ctx.totals.warnings)


def test_totals_missing_total():
    """No TotalValue → match must be None."""
    detections = _make_detections(
        ("Item", "A", 10, 10, 100, 30),
        ("Quantity", "1", 120, 10, 140, 30),
        ("Price", "5000", 160, 10, 200, 30),
    )

    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = detections

    spatial = SpatialTableStage()
    ctx = spatial.process(ctx)

    ctx.total_value = ReceiptField(value=None)
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.matches is None
    assert ctx.totals.total_value is None
    assert ctx.totals.sum_line_items == 5000.0


def test_totals_no_line_items():
    """Zero line items → match must be None."""
    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = []
    ctx.line_items = []

    ctx.total_value = ReceiptField(value="10000")
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.matches is None


def test_totals_whole_riel_rounding_drift():
    """Small rounding drift within tolerance → match True."""
    detections = _make_detections(
        ("Item", "A", 10, 10, 100, 30),
        ("Quantity", "1", 120, 10, 140, 30),
        ("Price", "5000", 160, 10, 200, 30),
        ("Item", "B", 10, 50, 100, 70),
        ("Quantity", "1", 120, 50, 140, 70),
        ("Price", "5000", 160, 50, 200, 70),
        ("Item", "C", 10, 90, 100, 110),
        ("Quantity", "1", 120, 90, 140, 110),
        ("Price", "10001", 160, 90, 200, 110),
        # 5000+5000+10001=20001, total=20000, diff=1 within tolerance
    )

    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = detections

    spatial = SpatialTableStage()
    ctx = spatial.process(ctx)

    ctx.total_value = ReceiptField(value="20000")
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.matches is True


def test_totals_currency_mismatch_does_not_nullify_match():
    """Currency disagreement should warn but not override arithmetic match."""
    detections = _make_detections(
        ("Item", "A", 10, 10, 100, 30),
        ("Quantity", "1", 120, 10, 140, 30),
        ("Price", "USD 5", 160, 10, 200, 30),
        ("Item", "B", 10, 50, 100, 70),
        ("Quantity", "1", 120, 50, 140, 70),
        ("Price", "USD 5", 160, 50, 200, 70),
        # 5+5=10
    )

    ctx = PipelineContext(image_path=Path("dummy.jpg"))
    ctx.detections = detections

    spatial = SpatialTableStage()
    ctx = spatial.process(ctx)

    ctx.total_value = ReceiptField(value="KHR 10")
    tv = TotalsValidationStage()
    ctx = tv.process(ctx)

    assert ctx.totals.matches is True
    assert any("currency mismatch" in w for w in ctx.totals.warnings), (
        f"expected currency warning, got {ctx.totals.warnings}"
    )
