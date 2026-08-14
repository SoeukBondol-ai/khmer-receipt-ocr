"""Unified receipt analyzer: YOLO detection → crop → OCR → structured fields.

The trained YOLOv11 model (``model/best.pt``) detects the six receipt fields
directly, so there is no need for the old hardcoded regex extraction. This
module runs inference, crops each detected box, OCRs the crop, and assembles
a clean ``ReceiptAnalysisResponse`` in a single pass.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from PIL import Image

from app.schemas.receipt import (
    ReceiptAnalysisResponse,
    ReceiptDetection,
    ReceiptField,
    ReceiptLineItem,
)

# The exact six classes produced by the trained model.
FIELD_CLASSES = {
    0: "InvoiceNumber",
    1: "Item",
    2: "LineItem",
    3: "Price",
    4: "Quantity",
    5: "TotalValue",
}

# Classes that belong to the line-item table region (everything else is a
# top-level field: InvoiceNumber / TotalValue).
LINE_ITEM_CLASSES = {"Item", "LineItem", "Price", "Quantity"}

# Padding (px) added around each crop before OCR so glyph edges aren't clipped.
CROP_PADDING = 8

# A date/time-looking value (e.g. "20/03/2019 13.08") should not win the
# InvoiceNumber slot when a real alphanumeric number is also detected.
_DATE_LIKE_RE = re.compile(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}")

# Currency prefixes to strip when validating that OCR text is a money amount.
_CURRENCY_PREFIX_RE = re.compile(r"^\s*(?:KHR|Riel|USD|៛|\$|Rp)\s*", re.IGNORECASE)


def _looks_like_amount(text: str) -> bool:
    """True when text is a money amount (e.g. '4,000', 'KHR 96.000', '1.95').

    Rejects values with non-currency letters such as '1 ចានគូច' (a unit, not
    a price).
    """
    stripped = _CURRENCY_PREFIX_RE.sub("", (text or "").strip())
    if not stripped:
        return False
    return stripped.replace(",", "").replace(".", "").isdigit()


class ReceiptAnalyzer:
    """Loads YOLO lazily, runs detection + crop OCR, returns structured fields.

    OCR backend is chosen automatically: NextSpell (Kiri cloud) when
    credentials are configured, otherwise local Tesseract.
    """

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.25,
        nextspell_username: str = "",
        nextspell_secret_key: str = "",
        tesseract_lang: str = "khm+eng",
        tesseract_cmd: str = "tesseract",
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.nextspell_username = nextspell_username
        self.nextspell_secret_key = nextspell_secret_key
        self.tesseract_lang = tesseract_lang
        self.tesseract_cmd = tesseract_cmd
        self._model = None
        self._nextspell_client = None
        self._tesseract_ok: bool | None = None

    # -- model ----------------------------------------------------------------
    @property
    def model(self):
        """Lazy-load the YOLO model so server startup stays fast."""
        if self._model is None:
            from ultralytics import YOLO

            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"YOLO model not found at {self.model_path.absolute()}. "
                    "Set YOLO_MODEL_PATH in .env to your best.pt."
                )
            self._model = YOLO(str(self.model_path))
        return self._model

    # -- OCR backend ----------------------------------------------------------
    @property
    def _use_nextspell(self) -> bool:
        return bool(self.nextspell_username and self.nextspell_secret_key)

    @property
    def nextspell_client(self):
        if self._nextspell_client is None:
            from nextocr import NextOCRClient

            self._nextspell_client = NextOCRClient(
                username=self.nextspell_username,
                secretkey=self.nextspell_secret_key,
            )
        return self._nextspell_client

    def ocr_available(self) -> bool:
        if self._use_nextspell:
            return True
        if self._tesseract_ok is None:
            self._tesseract_ok = shutil.which(self.tesseract_cmd) is not None
        return self._tesseract_ok

    def active_ocr_backend(self) -> str:
        if self._use_nextspell:
            return "nextspell"
        return "tesseract" if self.ocr_available() else "none"

    # -- main -----------------------------------------------------------------
    def analyze(self, image_path: Path | str) -> ReceiptAnalysisResponse:
        image_path = Path(image_path)
        image = self._load_image(image_path)
        width, height = image.size

        detections = self._detect(image_path, image)

        invoice_number = self._pick_invoice_number(detections)
        total_value = self._pick_field(detections, "TotalValue")
        line_items = self._build_line_items(detections)

        return ReceiptAnalysisResponse(
            invoice_number=invoice_number,
            total_value=total_value,
            line_items=line_items,
            detections=detections,
            image_width=width,
            image_height=height,
            ocr_available=self.ocr_available(),
            ocr_backend=self.active_ocr_backend(),
        )

    # -- internals ------------------------------------------------------------
    def _load_image(self, image_path: Path) -> Image.Image:
        return Image.open(image_path).convert("RGB")

    def _detect(
        self, image_path: Path, image: Image.Image
    ) -> list[ReceiptDetection]:
        results = self.model(str(image_path), conf=self.confidence_threshold)
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes: list[tuple[str, int, float, list[float]]] = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = result.names.get(
                class_id, FIELD_CLASSES.get(class_id, "unknown")
            )
            xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            confidence = float(box.conf[0])
            boxes.append((class_name, class_id, confidence, xyxy))

        # OCR each crop. Parallelize when using the cloud backend (NextSpell)
        # since it is network-bound.
        if self.ocr_available():
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=6) as pool:
                texts = list(
                    pool.map(lambda box: self._ocr_crop(image, box[3]), boxes)
                )
        else:
            texts = [None] * len(boxes)

        return [
            ReceiptDetection(
                class_name=class_name,
                class_id=class_id,
                confidence=confidence,
                bbox=bbox,
                text=text,
            )
            for (class_name, class_id, confidence, bbox), text in zip(boxes, texts)
        ]

    def _ocr_crop(self, image: Image.Image, xyxy: list[float]) -> str | None:
        if not self.ocr_available():
            return None

        crop = self._prepare_crop(image, xyxy)
        if crop is None:
            return None

        if self._use_nextspell:
            return self._ocr_nextspell(crop)
        return self._ocr_tesseract(crop)

    def _prepare_crop(
        self, image: Image.Image, xyxy: list[float]
    ) -> Image.Image | None:
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        x1 = max(0, x1 - CROP_PADDING)
        y1 = max(0, y1 - CROP_PADDING)
        x2 = min(image.width, x2 + CROP_PADDING)
        y2 = min(image.height, y2 + CROP_PADDING)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = image.crop((x1, y1, x2, y2))

        # Upscale small crops — OCR engines struggle with tiny text.
        if crop.width < 120 or crop.height < 36:
            scale = 3
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        return crop

    def _ocr_nextspell(self, crop: Image.Image) -> str | None:
        import io

        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        try:
            text = self.nextspell_client.ocr_bytes(
                buf.getvalue(), filename="crop.png"
            )
        except Exception:
            return None
        return " ".join(text.split()) or None

    def _ocr_tesseract(self, crop: Image.Image) -> str | None:
        import pytesseract

        # Point pytesseract at our binary (which may be a local wrapper).
        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        try:
            text = pytesseract.image_to_string(
                crop, lang=self.tesseract_lang, config="--psm 6"
            )
        except Exception:
            return None
        return " ".join(text.split()) or None

    def _pick_field(
        self, detections: list[ReceiptDetection], class_name: str
    ) -> ReceiptField:
        matches = [d for d in detections if d.class_name == class_name]
        if not matches:
            return ReceiptField()
        best = max(matches, key=lambda d: d.confidence)
        return ReceiptField(value=best.text, confidence=best.confidence, bbox=best.bbox)

    def _pick_invoice_number(
        self, detections: list[ReceiptDetection]
    ) -> ReceiptField:
        """Pick the InvoiceNumber detection, preferring a real number over a date.

        The model sometimes returns a date/time region (e.g. "20/03/2019 13.08")
        as a second, higher-confidence InvoiceNumber box. Score candidates so an
        alphanumeric value wins.
        """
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
            elif _DATE_LIKE_RE.search(text):
                score -= 0.3  # date/time stamp → unlikely to be the invoice number
            elif re.search(r"[A-Za-z]", text) and re.search(r"\d", text):
                score += 0.2  # letters + digits → typical receipt/invoice number
            if score > best_score:
                best_score = score
                best = det

        assert best is not None

        # If the only candidate(s) look like a date/time stamp, the model did
        # not find the real invoice number — report empty rather than a date.
        if _DATE_LIKE_RE.search(best.text or ""):
            return ReceiptField()

        return ReceiptField(
            value=best.text, confidence=best.confidence, bbox=best.bbox
        )

    def _build_line_items(
        self, detections: list[ReceiptDetection]
    ) -> list[ReceiptLineItem]:
        cells = [d for d in detections if d.class_name in LINE_ITEM_CLASSES]
        if not cells:
            return []

        items: list[ReceiptLineItem] = []
        for row in self._cluster_rows(cells):
            name: str | None = None
            price: str | None = None
            quantity: str | None = None
            confidence = 0.0

            for d in row:
                confidence = max(confidence, d.confidence)
                if d.class_name == "Item" and name is None:
                    name = d.text
                elif d.class_name == "Price" and price is None:
                    # Only accept a value that actually looks like money.
                    if _looks_like_amount(d.text or ""):
                        price = d.text
                elif d.class_name == "Quantity" and quantity is None:
                    quantity = d.text

            # Fallback: a row detected only as a LineItem uses its full text.
            if name is None:
                for d in row:
                    if d.class_name == "LineItem":
                        name = d.text
                        break

            # Always emit the row — even when OCR is unavailable (text is None)
            # the row still represents a real detected line item.
            items.append(
                ReceiptLineItem(
                    name=name,
                    quantity=quantity,
                    price=price,
                    confidence=round(confidence, 4),
                )
            )
        return self._dedupe_items(items)

    @staticmethod
    def _dedupe_items(
        items: list[ReceiptLineItem],
    ) -> list[ReceiptLineItem]:
        """Merge duplicate rows (the model often emits overlapping boxes for
        the same item). Rows with the same normalized name are merged, filling
        in price/quantity from whichever copy carries them."""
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
    def _cluster_rows(cells: list[ReceiptDetection]) -> list[list[ReceiptDetection]]:
        """Group detections into table rows by vertical overlap.

        ``LineItem`` boxes span the whole row and overlap the nested ``Item`` /
        ``Price`` / ``Quantity`` cells, so vertical overlap (≥ half of the
        smaller box height) is the natural row signal.
        """
        ordered = sorted(cells, key=lambda d: d.bbox[1])
        rows: list[list[ReceiptDetection]] = []

        for det in ordered:
            det_top, det_bottom = det.bbox[1], det.bbox[3]
            det_height = det_bottom - det_top
            placed = False

            for row in rows:
                row_top = min(r.bbox[1] for r in row)
                row_bottom = max(r.bbox[3] for r in row)
                row_height = row_bottom - row_top
                overlap = min(det_bottom, row_bottom) - max(det_top, row_top)
                if overlap >= 0.5 * min(det_height, row_height):
                    row.append(det)
                    placed = True
                    break

            if not placed:
                rows.append([det])

        return rows
