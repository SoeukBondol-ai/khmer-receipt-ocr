"""Unified receipt analyzer: YOLO detection → crop OCR → structured fields.

Orchestrates the whole pipeline in one pass:

    YOLO detects the 7 receipt fields (labels.py)
    → each box is OCR'd via OcrEngine, with a retry pass (ocr.py)
    → amounts (amounts.py) and dates (dates.py) normalize the raw text
    → line items are clustered into rows and totals are cross-validated
    → a clean ``ReceiptAnalysisResponse`` comes out

Nothing here knows how OCR or money parsing work — those live in their own
modules so they can be tested and improved independently.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from app.schemas.receipt import (
    ReceiptAnalysisResponse,
    ReceiptDetection,
    ReceiptField,
    ReceiptLineItem,
    ReceiptTotals,
)
from app.services.amounts import (
    DEFAULT_TOLERANCE,
    looks_like_amount,
    parse_amount,
    parse_quantity,
    validate_totals,
)
from app.services.dates import date_iso, is_date_like
from app.services.imaging import blank_image, jpeg_bytes
from app.services.labels import FIELD_CLASSES, LINE_ITEM_CLASSES
from app.services.ocr import OcrEngine
from app.services.preprocess import preprocess as preprocess_image
from app.services.training import TrainingCollector


class ReceiptAnalyzer:
    """Loads YOLO lazily and turns a receipt image into structured data."""

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.25,
        nextspell_username: str = "",
        nextspell_secret_key: str = "",
        tesseract_lang: str = "khm+eng",
        tesseract_cmd: str = "tesseract",
        preprocess: bool = True,
        training_dir: Path | str = "storage/training",
        training_enabled: bool = True,
        low_conf_threshold: float = 0.6,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.preprocess = preprocess
        self.training = (
            TrainingCollector(
                root=training_dir,
                enabled=training_enabled,
                low_conf_threshold=low_conf_threshold,
            )
            if training_enabled
            else None
        )
        self.ocr = OcrEngine(
            nextspell_username=nextspell_username,
            nextspell_secret_key=nextspell_secret_key,
            tesseract_lang=tesseract_lang,
            tesseract_cmd=tesseract_cmd,
        )
        self._model = None

    # -- model ----------------------------------------------------------------
    @property
    def model(self):
        """Lazy-load the YOLO model so server startup stays fast."""
        if self._model is None:
            from ultralytics import YOLO

            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"YOLO model not found at {self.model_path.absolute()}. "
                    "Set YOLO_MODEL_PATH in .env to your V3 weights file."
                )
            self._model = YOLO(str(self.model_path))
        return self._model

    # -- OCR (delegated) ------------------------------------------------------
    def ocr_available(self) -> bool:
        return self.ocr.available

    def active_ocr_backend(self) -> str:
        return self.ocr.backend_name

    # -- main -----------------------------------------------------------------
    def analyze(
        self, image_path: Path | str, *, receipt_id: str | None = None
    ) -> ReceiptAnalysisResponse:
        """Analyze a receipt image and return the structured response."""
        response, _ = self._analyze_parts(image_path, receipt_id=receipt_id)
        return response

    def analyze_with_artifacts(
        self, image_path: Path | str, *, receipt_id: str | None = None
    ) -> tuple[ReceiptAnalysisResponse, bytes]:
        """Analyze and also return the annotated image as JPEG bytes.

        Used by the API when bucket storage is enabled, so the annotated image
        can be persisted next to the result JSON under the same receipt_id.
        """
        response, annotated = self._analyze_parts(
            image_path, receipt_id=receipt_id
        )
        return response, jpeg_bytes(annotated)

    def _analyze_parts(
        self, image_path: Path | str, *, receipt_id: str | None = None
    ) -> tuple[ReceiptAnalysisResponse, np.ndarray]:
        image_path = Path(image_path)
        image = self._load_image(image_path)
        if self.preprocess:
            # Deskew/upscale/contrast before inference so the model sees clean
            # text; crops for OCR come from the same processed image.
            image, _ = preprocess_image(image)
        width, height = image.size

        detections, annotated = self._detect(image)

        invoice_number = self._pick_invoice_number(detections)
        total_value = self._pick_field(detections, "TotalValue")
        date, date_iso_value = self._pick_date(detections)
        merchant_name = self._pick_field(detections, "MerchantName")
        line_items = self._build_line_items(detections)
        totals = self._compute_totals(total_value, line_items)

        if self.training is not None:
            self.training.record(
                image,
                detections,
                totals,
                receipt_id or "",
                ocr_available=self.ocr_available(),
            )

        return (
            ReceiptAnalysisResponse(
                date=date,
                date_iso=date_iso_value,
                merchant_name=merchant_name,
                invoice_number=invoice_number,
                total_value=total_value,
                line_items=line_items,
                totals=totals,
                detections=detections,
                image_width=width,
                image_height=height,
                ocr_available=self.ocr_available(),
                ocr_backend=self.active_ocr_backend(),
            ),
            annotated,
        )

    # -- detection + OCR ------------------------------------------------------
    def _load_image(self, image_path: Path) -> Image.Image:
        return Image.open(image_path).convert("RGB")

    def _detect(
        self, image: Image.Image
    ) -> tuple[list[ReceiptDetection], np.ndarray]:
        results = self.model(image, conf=self.confidence_threshold)
        if not results:
            return [], blank_image(image.width, image.height)

        result = results[0]
        annotated = result.plot()  # RGB copy with boxes + labels drawn
        if result.boxes is None or len(result.boxes) == 0:
            return [], annotated

        boxes = [
            (
                result.names.get(class_id, FIELD_CLASSES.get(class_id, "unknown")),
                class_id,
                float(box.conf[0]),
                [round(float(v), 1) for v in box.xyxy[0].tolist()],
            )
            for box in result.boxes
            for class_id in [int(box.cls[0])]
        ]
        texts = self.ocr.read_regions(image, [b[3] for b in boxes])

        return (
            [
                ReceiptDetection(
                    class_name=class_name,
                    class_id=class_id,
                    confidence=confidence,
                    bbox=bbox,
                    text=text,
                )
                for (class_name, class_id, confidence, bbox), text in zip(
                    boxes, texts
                )
            ],
            annotated,
        )

    # -- field picking --------------------------------------------------------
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
            elif is_date_like(text):
                score -= 0.3  # date/time stamp → unlikely to be the invoice number
            elif re.search(r"[A-Za-z]", text) and re.search(r"\d", text):
                score += 0.2  # letters + digits → typical receipt/invoice number
            if score > best_score:
                best_score = score
                best = det

        assert best is not None

        # If the only candidate(s) look like a date/time stamp, the model did
        # not find the real invoice number — report empty rather than a date.
        if is_date_like(best.text or ""):
            return ReceiptField()

        return ReceiptField(
            value=best.text, confidence=best.confidence, bbox=best.bbox
        )

    def _pick_date(
        self, detections: list[ReceiptDetection]
    ) -> tuple[ReceiptField, str | None]:
        """Best Date detection + its normalized ISO date.

        The Date box is often OCR'd empty or labeled as another class — the
        model sometimes tags the timestamp as InvoiceNumber. When the Date
        field itself yields no date, fall back to scanning *every* detection's
        text for the first date-shaped value.
        """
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

    # -- line items -----------------------------------------------------------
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
                    if looks_like_amount(d.text or ""):
                        price = d.text
                elif d.class_name == "Quantity" and quantity is None:
                    quantity = d.text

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
        return self._finalize_items(self._dedupe_items(items))

    @staticmethod
    def _finalize_items(items: list[ReceiptLineItem]) -> list[ReceiptLineItem]:
        """Fill in currency + line_total (qty × price) after deduping.

        Runs after ``_dedupe_items`` so merged rows see the merged quantity/
        price values. Rows without a parseable quantity keep ``line_total``
        as None — the totals check then reports them as uncomputable.
        """
        for item in items:
            amount = parse_amount(item.price) if item.price else None
            if amount is not None:
                item.currency = amount.currency
            quantity = parse_quantity(item.quantity) if item.quantity else None
            if amount is not None and quantity is not None:
                item.line_total = round(amount.amount * quantity, 2)
        return items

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

        The V3 model emits ``Item`` / ``Price`` / ``Quantity`` cells that share
        the same vertical band per table row, so vertical overlap (≥ half of
        the smaller box height) is the natural row signal.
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

    # -- totals ---------------------------------------------------------------
    def _compute_totals(
        self,
        total_field: ReceiptField,
        line_items: list[ReceiptLineItem],
    ) -> ReceiptTotals:
        """Normalize TotalValue and cross-check it against Σ(qty × price).

        Currency consistency is checked too: comparing a USD total against KHR
        line items would be meaningless, so that case is flagged and the
        numeric match is reported as unknown (None).
        """
        parsed_total = parse_amount(total_field.value)
        total_amount = parsed_total.amount if parsed_total else None
        total_currency = parsed_total.currency if parsed_total else None

        matches, line_sum, warnings = validate_totals(
            total_amount,
            [item.line_total for item in line_items],
            tolerance=DEFAULT_TOLERANCE,
        )

        line_currencies = {item.currency for item in line_items if item.currency}
        if line_currencies:
            line_currency = next(iter(line_currencies))
            if total_currency and total_currency != line_currency:
                warnings.append(
                    f"currency mismatch: total in {total_currency}, "
                    f"line items in {line_currency}"
                )
                matches = None
            elif not total_currency and line_currency != "KHR":
                warnings.append(
                    f"total has no currency but line items are in {line_currency}"
                )
                matches = None

        return ReceiptTotals(
            currency=total_currency,
            total_value_raw=total_field.value,
            total_value=total_amount,
            sum_line_items=line_sum,
            matches=matches,
            tolerance=DEFAULT_TOLERANCE,
            warnings=warnings,
        )
