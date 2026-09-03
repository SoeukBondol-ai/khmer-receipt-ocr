"""Base classes and data context for the modular document pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.schemas.receipt import (
    PreprocessingInfo,
    ReceiptAnalysisResponse,
    ReceiptDetection,
    ReceiptField,
    ReceiptLineItem,
    ReceiptTotals,
)


@dataclass
class PipelineContext:
    """Shared mutable state passed down through pipeline stages."""

    image_path: Path
    receipt_id: str | None = None
    original_image: Image.Image | None = None
    processed_image: Image.Image | None = None
    annotated_image: np.ndarray | None = None
    image_width: int = 0
    image_height: int = 0

    # Intermediate and final data
    detections: list[ReceiptDetection] = field(default_factory=list)
    date: ReceiptField = field(default_factory=ReceiptField)
    date_iso: str | None = None
    merchant_name: ReceiptField = field(default_factory=ReceiptField)
    invoice_number: ReceiptField = field(default_factory=ReceiptField)
    total_value: ReceiptField = field(default_factory=ReceiptField)
    line_items: list[ReceiptLineItem] = field(default_factory=list)
    totals: ReceiptTotals = field(default_factory=ReceiptTotals)

    # Engine status & Metadata
    ocr_available: bool = True
    ocr_backend: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def build_response(self) -> ReceiptAnalysisResponse:
        return ReceiptAnalysisResponse(
            date=self.date,
            date_iso=self.date_iso,
            merchant_name=self.merchant_name,
            invoice_number=self.invoice_number,
            total_value=self.total_value,
            line_items=self.line_items,
            totals=self.totals,
            receipt_id=self.receipt_id,
            detections=self.detections,
            image_width=self.image_width,
            image_height=self.image_height,
            preprocessing=PreprocessingInfo.model_validate(
                self.metadata.get("preprocessing", {})
            ),
            ocr_available=self.ocr_available,
            ocr_backend=self.ocr_backend,
        )


class PipelineStage(ABC):
    """Abstract Base Class for a pipeline stage."""

    @abstractmethod
    def process(self, context: PipelineContext) -> PipelineContext:
        """Process the context and return the updated context."""
        pass
