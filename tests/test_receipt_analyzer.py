"""Tests for the unified YOLO receipt analyzer (no model/OCR needed).

These exercise the row-clustering and field-assignment logic directly with
synthetic detections, so they run fast and don't require the model weights
or Tesseract.
"""

from fastapi.testclient import TestClient

from app.api.v1.routes.analyze import _resolve_extension
from app.core.exceptions import HTTPException
from app.main import app
from app.schemas.receipt import ReceiptDetection, ReceiptLineItem
from app.services.receipt_analyzer import ReceiptAnalyzer

CLASS_IDS = {
    "InvoiceNumber": 0,
    "Item": 1,
    "LineItem": 2,
    "Price": 3,
    "Quantity": 4,
    "TotalValue": 5,
}


def _det(class_name, x1, y1, x2, y2, conf=0.8, text=None):
    return ReceiptDetection(
        class_name=class_name,
        class_id=CLASS_IDS[class_name],
        confidence=conf,
        bbox=[x1, y1, x2, y2],
        text=text,
    )


def _analyzer() -> ReceiptAnalyzer:
    return ReceiptAnalyzer("model/best.pt")


def test_cluster_rows_groups_vertically_overlapping_boxes():
    analyzer = _analyzer()
    cells = [
        _det("LineItem", 50, 196, 511, 235, conf=0.55, text="row"),
        _det("Item", 52, 202, 294, 235, conf=0.41, text="Milk"),
        _det("LineItem", 49, 240, 605, 281, conf=0.54, text="other"),
    ]
    rows = analyzer._cluster_rows(cells)
    assert len(rows) == 2
    assert len(rows[0]) == 2  # LineItem + nested Item
    assert len(rows[1]) == 1


def test_build_line_items_assigns_name_quantity_price():
    analyzer = _analyzer()
    detections = [
        _det("LineItem", 50, 196, 511, 235, conf=0.55, text="whole row"),
        _det("Item", 52, 202, 294, 235, conf=0.41, text="Milk"),
        _det("Quantity", 300, 200, 330, 230, conf=0.7, text="2"),
        _det("Price", 400, 200, 480, 230, conf=0.6, text="4500"),
    ]
    items = analyzer._build_line_items(detections)
    assert len(items) == 1
    item = items[0]
    assert item.name == "Milk"
    assert item.quantity == "2"
    assert item.price == "4500"


def test_build_line_items_lineitem_fallback_name():
    analyzer = _analyzer()
    items = analyzer._build_line_items(
        [_det("LineItem", 50, 196, 511, 235, conf=0.55, text="whole row text")]
    )
    assert items[0].name == "whole row text"


def test_build_line_items_emits_rows_even_without_ocr():
    analyzer = _analyzer()
    items = analyzer._build_line_items(
        [_det("Item", 52, 202, 294, 235, conf=0.41, text=None)]
    )
    assert len(items) == 1
    assert items[0].name is None


def test_pick_invoice_number_prefers_alphanumeric_over_date():
    analyzer = _analyzer()
    dets = [
        _det("InvoiceNumber", 377, 375, 546, 404, conf=0.507, text="20/03/2019 13.08"),
        _det("InvoiceNumber", 401, 345, 545, 374, conf=0.482, text="RC190320/054"),
    ]
    field = analyzer._pick_invoice_number(dets)
    assert field.value == "RC190320/054"


def test_pick_invoice_number_returns_empty_when_only_dates():
    analyzer = _analyzer()
    dets = [
        _det(
            "InvoiceNumber", 377, 375, 546, 404, conf=0.577, text="06-11-2022 8:50 PM"
        ),
        _det(
            "InvoiceNumber", 722, 100, 1009, 143, conf=0.441, text="06-11-2022 7:46 PM"
        ),
    ]
    field = analyzer._pick_invoice_number(dets)
    # A date/time stamp is not an invoice number — report empty instead.
    assert field.value is None


def test_looks_like_amount():
    from app.services.receipt_analyzer import _looks_like_amount

    assert _looks_like_amount("4,000")
    assert _looks_like_amount("KHR 96.000")
    assert _looks_like_amount("1.95")
    assert _looks_like_amount("$2.50")
    assert not _looks_like_amount("1 ចានគូច")  # a unit, not money
    assert not _looks_like_amount("")


def test_build_line_items_rejects_non_amount_price():
    analyzer = _analyzer()
    detections = [
        _det("Item", 50, 200, 200, 240, conf=0.5, text="អន្ទង់"),
        _det("Price", 900, 200, 1000, 240, conf=0.7, text="1 ចានគូច"),
    ]
    items = analyzer._build_line_items(detections)
    assert items[0].name == "អន្ទង់"
    assert items[0].price is None


def test_dedupe_items_merges_same_name_and_fills_price():
    analyzer = _analyzer()
    items = [
        ReceiptLineItem(
            name="1 I - Tea With Milk", quantity=None, price=None, confidence=0.75
        ),
        ReceiptLineItem(
            name="1 I - Tea With Milk", quantity=None, price="1.95", confidence=0.66
        ),
    ]
    result = analyzer._dedupe_items(items)
    assert len(result) == 1
    assert result[0].name == "1 I - Tea With Milk"
    assert result[0].price == "1.95"


def test_dedupe_items_keeps_distinct_items():
    analyzer = _analyzer()
    items = [
        ReceiptLineItem(name="Tea", quantity=None, price="1.95", confidence=0.75),
        ReceiptLineItem(name="Coffee", quantity=None, price="2.50", confidence=0.8),
    ]
    result = analyzer._dedupe_items(items)
    assert len(result) == 2


def test_analyze_endpoint_rejects_unsupported_type():
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analyze",
            files={"file": ("doc.txt", b"hello", "text/plain")},
        )
    assert resp.status_code == 400


def test_resolve_extension_accepts_jpeg_variants():
    assert _resolve_extension("image/jpeg", "x.jpg") == ".jpg"
    assert _resolve_extension("image/jpg", "x.jpg") == ".jpg"
    assert _resolve_extension("image/png", "x.png") == ".png"


def test_resolve_extension_falls_back_to_filename():
    # Browsers/clients sometimes send a generic content type.
    assert _resolve_extension("application/octet-stream", "receipt.jpg") == ".jpg"
    assert _resolve_extension(None, "receipt.jpeg") == ".jpg"
    assert _resolve_extension("", "receipt.png") == ".png"


def test_resolve_extension_rejects_pdf_and_unknown():
    for content_type, filename in [
        ("application/pdf", "doc.pdf"),
        ("application/pdf", "doc.jpg"),  # pdf content type is never accepted
        ("text/plain", "doc.txt"),
    ]:
        try:
            _resolve_extension(content_type, filename)
            assert False, f"expected HTTPException for {content_type} {filename}"
        except HTTPException as exc:
            assert exc.status_code == 400
