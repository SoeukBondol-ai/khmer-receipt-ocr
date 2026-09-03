"""Tests for the unified YOLO receipt analyzer (no model/OCR needed).

These exercise the row-clustering and field-assignment logic directly with
synthetic detections, so they run fast and don't require the model weights
or Tesseract.
"""

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from app.api.v1.routes.analyze import _resolve_extension
from app.core.exceptions import HTTPException
from app.main import app
from app.schemas.receipt import ReceiptDetection, ReceiptLineItem
from app.services.receipt_analyzer import ReceiptAnalyzer

CLASS_IDS = {
    "Date": 0,
    "InvoiceNumber": 1,
    "Item": 2,
    "MerchantName": 3,
    "Price": 4,
    "Quantity": 5,
    "TotalValue": 6,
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
    return ReceiptAnalyzer("model/best_v4.pt")


def test_processed_preview_is_bounded_jpeg_data_url():
    image = Image.new("RGB", (2400, 1200), "white")

    data_url = ReceiptAnalyzer._processed_preview_data_url(image)

    prefix, encoded = data_url.split(",", 1)
    preview = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert prefix == "data:image/jpeg;base64"
    assert preview.size == (1600, 800)


def test_cluster_rows_groups_vertically_overlapping_boxes():
    analyzer = _analyzer()
    cells = [
        _det("Item", 52, 196, 294, 235, conf=0.55, text="Milk"),
        _det("Price", 400, 200, 480, 235, conf=0.6, text="4500"),
        _det("Item", 52, 240, 294, 281, conf=0.54, text="Coffee"),
        _det("Price", 400, 245, 480, 281, conf=0.6, text="2000"),
    ]
    rows = analyzer._cluster_rows(cells)
    assert len(rows) == 2
    assert len(rows[0]) == 2  # row 1: Item + Price
    assert len(rows[1]) == 2  # row 2: Item + Price


def test_build_line_items_assigns_name_quantity_price():
    analyzer = _analyzer()
    detections = [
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


def test_build_line_items_single_item_row_uses_item_text():
    analyzer = _analyzer()
    items = analyzer._build_line_items(
        [_det("Item", 52, 202, 294, 235, conf=0.55, text="Milk")]
    )
    assert items[0].name == "Milk"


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
    from app.services.amounts import looks_like_amount

    assert looks_like_amount("4,000")
    assert looks_like_amount("KHR 96.000")
    assert looks_like_amount("1.95")
    assert looks_like_amount("$2.50")
    assert not looks_like_amount("1 ចានគូច")  # a unit, not money
    assert not looks_like_amount("")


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


def test_enhance_for_ocr_doubles_size_and_grayscales():
    from PIL import Image

    analyzer = _analyzer()
    crop = Image.new("RGB", (20, 10), (200, 200, 200))
    enhanced = analyzer.ocr._enhance(crop)
    assert enhanced.size == (40, 20)
    assert enhanced.mode == "L"


def test_ocr_crop_retries_with_enhancement(monkeypatch):
    from PIL import Image

    # NextSpell creds make ocr.available True without any network call —
    # the engine's _attempt is monkeypatched below.
    analyzer = ReceiptAnalyzer(
        "model/best_v4.pt",
        nextspell_username="user",
        nextspell_secret_key="secret",
    )

    calls: list[tuple[str, bool]] = []

    def fake_attempt(crop, psm, enhance):
        calls.append((psm, enhance))
        return None if not enhance else "MILK"

    monkeypatch.setattr(analyzer.ocr, "_attempt", fake_attempt)
    image = Image.new("RGB", (100, 100), "white")

    assert analyzer.ocr.read_region(image, [10, 10, 50, 40]) == "MILK"
    # Primary attempt (psm 6, no enhance) failed → retried enhanced (psm 4).
    assert calls == [("6", False), ("4", True)]


def test_ocr_crop_skips_retry_when_first_attempt_succeeds(monkeypatch):
    from PIL import Image

    analyzer = ReceiptAnalyzer(
        "model/best_v4.pt",
        nextspell_username="user",
        nextspell_secret_key="secret",
    )
    calls: list[tuple[str, bool]] = []

    def fake_attempt(crop, psm, enhance):
        calls.append((psm, enhance))
        return "OK"

    monkeypatch.setattr(analyzer.ocr, "_attempt", fake_attempt)
    image = Image.new("RGB", (100, 100), "white")

    assert analyzer.ocr.read_region(image, [10, 10, 50, 40]) == "OK"
    assert calls == [("6", False)]


def test_pick_date_uses_date_box():
    analyzer = _analyzer()
    detections = [
        _det("Date", 100, 100, 300, 150, conf=0.75, text="20/03/2019 13.08"),
        _det("InvoiceNumber", 400, 300, 550, 350, conf=0.6, text="RC190320/054"),
    ]
    field, iso = analyzer._pick_date(detections)
    assert field.value == "20/03/2019 13.08"
    assert iso == "2019-03-20"


def test_pick_date_falls_back_to_other_detections():
    """Date box OCR is empty → the date is recovered from another box."""
    analyzer = _analyzer()
    detections = [
        _det("Date", 100, 100, 300, 150, conf=0.75, text=None),  # OCR dropped it
        _det(
            "InvoiceNumber",
            400,
            300,
            550,
            350,
            conf=0.6,
            text="06-11-2022 8:50 PM",  # model tagged the timestamp as the invoice no.
        ),
        _det("MerchantName", 10, 10, 200, 60, conf=0.9, text="CHAO DOI COFFEE"),
    ]
    field, iso = analyzer._pick_date(detections)
    assert iso == "2022-11-06"
    assert field.value == "06-11-2022 8:50 PM"
