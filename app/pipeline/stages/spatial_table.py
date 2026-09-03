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

        # Merge orphaned description lines into preceding line items (CORD multi-line standard)
        consolidated = self._merge_continuation_lines(raw_items)
        merged = self._dedupe_items(consolidated)
        context.line_items = self._finalize_items(merged)
        return context

    @staticmethod
    def _merge_continuation_lines(items: list[ReceiptLineItem]) -> list[ReceiptLineItem]:
        """Merge description-only rows into the preceding item with price."""
        consolidated: list[ReceiptLineItem] = []
        for item in items:
            if (
                item.name
                and not item.price
                and not item.quantity
                and consolidated
                and consolidated[-1].name
                and consolidated[-1].price is not None
            ):
                # Attach as continuation of the preceding item
                prev = consolidated[-1]
                prev.name = f"{prev.name} {item.name}".strip()
                prev.confidence = max(prev.confidence, item.confidence)
            else:
                consolidated.append(item)
        return consolidated

    @staticmethod
    def cluster_cells_into_rows(
        cells: list[ReceiptDetection], vertical_threshold: float = 0.5
    ) -> list[list[ReceiptDetection]]:
        """Cluster 2D bounding boxes into horizontal table rows using adaptive center distance."""
        # Sort boxes primarily by vertical center (Y)
        sorted_cells = sorted(
            cells, key=lambda c: ((c.bbox[1] + c.bbox[3]) / 2, c.bbox[0])
        )
        rows: list[list[ReceiptDetection]] = []

        for cell in sorted_cells:
            c_center_y = (cell.bbox[1] + cell.bbox[3]) / 2
            c_height = max(1.0, cell.bbox[3] - cell.bbox[1])

            placed = False
            for row in rows:
                row_center_y = sum((item.bbox[1] + item.bbox[3]) / 2 for item in row) / len(row)
                avg_row_height = sum(item.bbox[3] - item.bbox[1] for item in row) / len(row)
                tolerance = max(c_height, avg_row_height) * 0.65

                if abs(c_center_y - row_center_y) <= tolerance:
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
