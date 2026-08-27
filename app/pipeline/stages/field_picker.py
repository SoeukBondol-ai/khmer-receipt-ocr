"""Field Extractor Stage for Top-Level Receipt Fields."""

from __future__ import annotations

import re

from app.pipeline.base import PipelineContext, PipelineStage
from app.schemas.receipt import ReceiptDetection, ReceiptField
from app.services.dates import date_iso, is_date_like


class FieldExtractorStage(PipelineStage):
    """Picks and normalizes top-level receipt fields (Date, InvoiceNumber, MerchantName, TotalValue)."""

    def process(self, context: PipelineContext) -> PipelineContext:
        context.invoice_number = self._pick_invoice_number(context.detections)
        context.total_value = self._pick_field(context.detections, "TotalValue")
        context.merchant_name = self._pick_field(context.detections, "MerchantName")
        context.date, context.date_iso = self._pick_date(context.detections)
        return context

    def _pick_field(
        self, detections: list[ReceiptDetection], class_name: str
    ) -> ReceiptField:
        matches = [d for d in detections if d.class_name == class_name]
        if not matches:
            return ReceiptField()
        best = max(matches, key=lambda d: d.confidence)
        return ReceiptField(value=best.text, confidence=best.confidence, bbox=best.bbox)

    def _pick_invoice_number(self, detections: list[ReceiptDetection]) -> ReceiptField:
        matches = [d for d in detections if d.class_name == "InvoiceNumber"]
        if not matches:
            return ReceiptField()

        best: ReceiptDetection | None = None
        best_score = float("-inf")
        for det in matches:
            text = (det.text or "").strip()
            score = det.confidence
            if not text:
                score -= 0.5
            elif is_date_like(text):
                score -= 0.3
            elif re.search(r"[A-Za-z]", text) and re.search(r"\d", text):
                score += 0.2
            if score > best_score:
                best_score = score
                best = det

        assert best is not None
        if is_date_like(best.text or ""):
            return ReceiptField()

        return ReceiptField(value=best.text, confidence=best.confidence, bbox=best.bbox)

    def _pick_date(
        self, detections: list[ReceiptDetection]
    ) -> tuple[ReceiptField, str | None]:
        field = self._pick_field(detections, "Date")
        iso = date_iso(field.value) if field.value else None
        if iso is not None:
            return field, iso

        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            found = date_iso(det.text) if det.text else None
            if found is not None:
                return (
                    ReceiptField(
                        value=det.text, confidence=det.confidence, bbox=det.bbox
                    ),
                    found,
                )
        return field, None
