"""Schemas for the unified YOLO-based receipt analysis endpoint.

This replaces the multi-step OCR → extract → layout flow. The trained model
already detects the six receipt fields, so the API returns them directly:

    class_id  class_name
    0         InvoiceNumber
    1         Item
    2         LineItem
    3         Price
    4         Quantity
    5         TotalValue
"""

from pydantic import BaseModel, Field


class ReceiptDetection(BaseModel):
    """One raw YOLO detection: class + box + OCR text of the cropped region."""

    class_name: str
    class_id: int
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(description="[x_min, y_min, x_max, y_max] in pixels")
    text: str | None = Field(default=None, description="OCR text of the cropped box")


class ReceiptField(BaseModel):
    """A top-level field extracted from a single detection (e.g. invoice number)."""

    value: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    bbox: list[float] | None = None


class ReceiptLineItem(BaseModel):
    """One line-item row: name + quantity + price."""

    name: str | None = None
    quantity: str | None = None
    price: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class ReceiptAnalysisResponse(BaseModel):
    """Result of analyzing a receipt image in a single call."""

    invoice_number: ReceiptField = Field(default_factory=ReceiptField)
    total_value: ReceiptField = Field(default_factory=ReceiptField)
    line_items: list[ReceiptLineItem] = Field(default_factory=list)
    detections: list[ReceiptDetection] = Field(default_factory=list)
    image_width: int | None = None
    image_height: int | None = None
    ocr_available: bool = True
    ocr_backend: str = ""
