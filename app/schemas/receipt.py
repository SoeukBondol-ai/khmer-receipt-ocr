from pydantic import BaseModel, Field


class ReceiptDetection(BaseModel):
    """One raw YOLO detection: class + box + OCR text of the cropped region."""

    class_name: str
    class_id: int
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(description="[x_min, y_min, x_max, y_max] in pixels")
    text: str | None = Field(default=None, description="OCR text of the cropped box")


class ReceiptField(BaseModel):
    """A top-level field extracted from a single detection (e.g. total value)."""

    value: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    bbox: list[float] | None = None


class ReceiptLineItem(BaseModel):
    """One line-item row: name + quantity + price, with a computed total."""

    name: str | None = None
    quantity: str | None = None
    price: str | None = None
    #: Normalized values derived from the OCR'd price/quantity (see amounts.py).
    currency: str | None = Field(
        default=None, description="ISO-ish currency of the price, e.g. KHR/USD"
    )
    line_total: float | None = Field(
        default=None, description="quantity × price, normalized to a float"
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class ReceiptTotals(BaseModel):
    """Normalized TotalValue plus the integrity cross-check against line items.

    ``matches`` is the answer to *"does this receipt add up?"*: True/False
    when both sides are computable, None when either is missing/unparseable.
    """

    currency: str | None = Field(default=None, description="KHR, USD, ... or None")
    total_value_raw: str | None = Field(
        default=None, description="raw OCR text of the TotalValue box"
    )
    total_value: float | None = Field(
        default=None, description="TotalValue normalized to a float"
    )
    sum_line_items: float | None = Field(
        default=None, description="Σ of line_total across all line items"
    )
    matches: bool | None = Field(
        default=None,
        description="True/False when both totals are computable, else None",
    )
    tolerance: float = Field(
        default=1.0, description="accepted drift between total and Σ line totals"
    )
    warnings: list[str] = Field(default_factory=list)


class PreprocessingInfo(BaseModel):
    """Image corrections applied before YOLO detection and crop OCR."""

    enabled: bool = True
    perspective_warped: bool = False
    deskew_angle: float = 0.0
    scale: float = 1.0
    contrast: bool = False
    trimmed: bool = False


class ReceiptAnalysisResponse(BaseModel):
    """Result of analyzing a receipt image in a single call."""

    date: ReceiptField = Field(default_factory=ReceiptField)
    date_iso: str | None = Field(
        default=None,
        description="Normalized date (ISO 8601 YYYY-MM-DD) from the Date detection",
    )
    merchant_name: ReceiptField = Field(default_factory=ReceiptField)
    invoice_number: ReceiptField = Field(default_factory=ReceiptField)
    total_value: ReceiptField = Field(default_factory=ReceiptField)
    line_items: list[ReceiptLineItem] = Field(default_factory=list)
    totals: ReceiptTotals = Field(default_factory=ReceiptTotals)
    receipt_id: str | None = Field(
        default=None,
        description="UUID (hex) that links the annotated image and result JSON",
    )
    image_hash: str | None = Field(
        default=None,
        description="64-bit perceptual hash (dHash) of the receipt image",
    )
    duplicate_of: str | None = Field(
        default=None,
        description="receipt_id of a previously seen identical receipt, if any",
    )
    artifacts: dict[str, str | None] = Field(
        default_factory=dict,
        description="Bucket keys/URLs of the paired artifacts when stored",
    )
    detections: list[ReceiptDetection] = Field(default_factory=list)
    image_width: int | None = None
    image_height: int | None = None
    preprocessing: PreprocessingInfo = Field(default_factory=PreprocessingInfo)
    processed_image_data_url: str | None = Field(
        default=None,
        description="Downsampled JPEG preview of the exact corrected image used by YOLO",
    )
    ocr_available: bool = True
    ocr_backend: str = ""
