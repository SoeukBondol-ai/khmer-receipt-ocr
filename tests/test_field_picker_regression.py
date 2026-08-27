"""Regression tests for :class:`FieldExtractorStage`.

Locks the invariant that the field picker never leaks values across receipts:
distinct detections must yield distinct extracted fields, and a receipt whose
Date/MerchantName fields are absent must yield empty results — never the values
extracted from a previously analyzed receipt.
"""

from app.pipeline.base import PipelineContext
from app.pipeline.stages.field_picker import FieldExtractorStage
from app.schemas.receipt import ReceiptDetection

CLASS_IDS = {
    "Date": 0,
    "InvoiceNumber": 1,
    "MerchantName": 3,
    "TotalValue": 6,
}


def _det(class_name, conf=0.9, text=None):
    return ReceiptDetection(
        class_name=class_name,
        class_id=CLASS_IDS[class_name],
        confidence=conf,
        bbox=[0, 0, 100, 50],
        text=text,
    )


def test_distinct_detections_yield_distinct_fields():
    stage = FieldExtractorStage()

    a = PipelineContext(image_path="a.jpg")
    a.detections = [_det("MerchantName", text="CHAO DOI COFFEE")]
    a = stage.process(a)

    b = PipelineContext(image_path="b.jpg")
    b.detections = [_det("MerchantName", text="STAR MART")]
    b = stage.process(b)

    assert a.merchant_name.value == "CHAO DOI COFFEE"
    assert b.merchant_name.value == "STAR MART"
    assert a.merchant_name.value != b.merchant_name.value


def test_absent_merchant_does_not_fall_back_to_leftover_value():
    stage = FieldExtractorStage()

    first = PipelineContext(image_path="first.jpg")
    first.detections = [_det("MerchantName", text="CHAO DOI COFFEE")]
    first = stage.process(first)
    assert first.merchant_name.value == "CHAO DOI COFFEE"

    second = PipelineContext(image_path="second.jpg")
    second.detections = [_det("InvoiceNumber", text="RC190320/054")]
    second = stage.process(second)

    assert second.merchant_name.value is None
    assert second.merchant_name.confidence == 0.0


def test_absent_date_does_not_fall_back_to_leftover_value():
    stage = FieldExtractorStage()

    first = PipelineContext(image_path="first.jpg")
    first.detections = [_det("Date", text="20/03/2019")]
    first = stage.process(first)
    assert first.date_iso == "2019-03-20"

    second = PipelineContext(image_path="second.jpg")
    second.detections = [_det("InvoiceNumber", text="RC190320/054")]
    second = stage.process(second)

    assert second.date.value is None
    assert second.date_iso is None


def test_empty_detections_yield_empty_fields():
    stage = FieldExtractorStage()

    ctx = PipelineContext(image_path="empty.jpg")
    ctx.detections = []
    ctx = stage.process(ctx)

    assert ctx.merchant_name.value is None
    assert ctx.date.value is None
    assert ctx.date_iso is None
    assert ctx.invoice_number.value is None
    assert ctx.total_value.value is None
