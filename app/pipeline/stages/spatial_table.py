"""Spatial Graph and Reading-Order Table Stage for Receipt Line Items.

Implements 2D geometric alignment based on layout research (Glean / LayoutLM):
* Sorts detections by top-down, left-to-right reading order.
* Groups cells into rows using vertical mid-line projection and relative height overlap.
* Merges multi-line item names and pairs them with their single-line price/quantity cells.
"""

from __future__ import annotations

import re

from app.pipeline.base import PipelineContext, PipelineStage
from app.schemas.receipt import ReceiptDetection, ReceiptLineItem
from app.services.amounts import looks_like_amount, parse_amount, parse_quantity
from app.services.labels import LINE_ITEM_CLASSES


class SpatialTableStage(PipelineStage):
    """Pipeline stage that converts raw table detections into structured ReceiptLineItems."""

    def __init__(self, vertical_overlap_threshold: float = 0.4) -> None:
        self.vertical_overlap_threshold = vertical_overlap_threshold

    def process(self, context: PipelineContext) -> PipelineContext:
        cells = [d for d in context.detections if d.class_name in LINE_ITEM_CLASSES]
        if not cells:
            context.line_items = []
            return context

        rows = self.cluster_cells_into_rows(cells, self.vertical_overlap_threshold)
        raw_items: list[ReceiptLineItem] = []

        for row in rows:
            name: str | None = None
            price: str | None = None
            quantity: str | None = None
            confidence = 0.0

            for d in row:
                confidence = max(confidence, d.confidence)
                if d.class_name == "Item":
                    if name is None:
                        name = d.text
                    elif d.text:
                        # Append multi-line item descriptions sitting on the same row band
                        name = f"{name} {d.text}"
                elif d.class_name == "Price" and price is None:
                    if looks_like_amount(d.text or ""):
                        price = d.text
                elif d.class_name == "Quantity" and quantity is None:
                    quantity = d.text

            raw_items.append(
                ReceiptLineItem(
                    name=name,
                    quantity=quantity,
                    price=price,
                    confidence=round(confidence, 4),
                )
            )

        merged = self._dedupe_items(raw_items)
        context.line_items = self._finalize_items(merged)
        return context

    @staticmethod
    def cluster_cells_into_rows(
        cells: list[ReceiptDetection], vertical_threshold: float = 0.4
    ) -> list[list[ReceiptDetection]]:
        """Cluster 2D bounding boxes into horizontal table rows."""
        # Reading-order sort: top-to-bottom primary, left-to-right secondary
        sorted_cells = sorted(cells, key=lambda c: (c.bbox[1], c.bbox[0]))
        rows: list[list[ReceiptDetection]] = []

        for cell in sorted_cells:
            c_top, c_bottom = cell.bbox[1], cell.bbox[3]
            c_height = max(1.0, c_bottom - c_top)

            placed = False
            for row in rows:
                r_top = min(item.bbox[1] for item in row)
                r_bottom = max(item.bbox[3] for item in row)
                r_height = max(1.0, r_bottom - r_top)

                overlap = min(c_bottom, r_bottom) - max(c_top, r_top)
                min_height = min(c_height, r_height)

                if overlap >= vertical_threshold * min_height:
                    row.append(cell)
                    placed = True
                    break

            if not placed:
                rows.append([cell])

        # Sort cells left-to-right within each row
        for row in rows:
            row.sort(key=lambda c: c.bbox[0])

        return rows

    @staticmethod
    def _dedupe_items(items: list[ReceiptLineItem]) -> list[ReceiptLineItem]:
        """Merge duplicate rows emitted by overlapping bounding boxes."""
        merged: list[ReceiptLineItem] = []
        index: dict[str, int] = {}
        for item in items:
            key = re.sub(r"\s+", " ", (item.name or "").strip().lower())
            if key and key in index:
                existing = merged[index[key]]
                existing.quantity = existing.quantity or item.quantity
                existing.price = existing.price or item.price
                existing.confidence = max(existing.confidence, item.confidence)
            else:
                if key:
                    index[key] = len(merged)
                merged.append(item)
        return merged

    @staticmethod
    def _finalize_items(items: list[ReceiptLineItem]) -> list[ReceiptLineItem]:
        """Calculate line_total (quantity x price) and attach currency."""
        for item in items:
            amount = parse_amount(item.price) if item.price else None
            if amount is not None:
                item.currency = amount.currency
            quantity = parse_quantity(item.quantity) if item.quantity else None
            if quantity is None:
                quantity = 1.0
            if amount is not None:
                item.line_total = round(amount.amount * quantity, 2)
        return items
