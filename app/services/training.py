"""Active-learning collector: save unsure predictions as training data.

Every analyzed receipt is a chance to improve the next model. When the
analyzer is unsure — low-confidence boxes, crops OCR couldn't read, a total
that doesn't add up, or no detections at all — the collector saves the
evidence under ``storage/training/``:

    <receipt_id>.jpg                    full (preprocessed) receipt, for context
    crops/<receipt_id>_<Class>_<n>.jpg  each flagged detection's crop
    manifest.jsonl                      append-only index (one line per sample)

Each manifest line carries the class, confidence, bbox, OCR text and the
``receipt_id``, which links back to the annotated image + result JSON in the
bucket. For *flagged* receipts, **every** detection is saved (not just the
errors) so the exported label files are complete — an unlabeled box would
otherwise teach the model to ignore it. To train V4: review the crops
(``scripts/review_labels.py``), export to a YOLO dataset
(``scripts/export_training_data.py``), and fine-tune
(``scripts/finetune.py``).

Writes are thread-safe (a single lock around the whole record) and never
crash the request — collection failures are logged and swallowed.
"""

from __future__ import annotations

import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from app.schemas.receipt import ReceiptDetection, ReceiptTotals

#: Default confidence below which a detection is flagged.
LOW_CONF_THRESHOLD = 0.6

#: Padding (px) around each saved crop so glyph edges aren't clipped.
CROP_PADDING = 4


class TrainingCollector:
    """Append-only collector of low-confidence / failed detections."""

    def __init__(
        self,
        root: Path | str = "storage/training",
        *,
        enabled: bool = True,
        low_conf_threshold: float = LOW_CONF_THRESHOLD,
    ) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.low_conf_threshold = low_conf_threshold
        self.crops_dir = self.root / "crops"
        self.manifest_path = self.root / "manifest.jsonl"
        self._lock = threading.Lock()

    # -- public ---------------------------------------------------------------
    def record(
        self,
        image: Image.Image,
        detections: list[ReceiptDetection],
        totals: ReceiptTotals,
        receipt_id: str,
        *,
        ocr_available: bool = True,
    ) -> None:
        """Save evidence for this receipt when the analysis was unsure.

        No-op when nothing is flagged, collection is disabled, or no
        receipt_id was supplied (e.g. direct analyzer use in scripts).
        """
        if not self.enabled or not receipt_id:
            return
        try:
            self._record(image, detections, totals, receipt_id, ocr_available)
        except Exception as exc:  # never fail a request over training data
            print(f"[training] record failed for {receipt_id}: {exc}", file=sys.stderr)

    # -- internals ------------------------------------------------------------
    def _record(
        self,
        image: Image.Image,
        detections: list[ReceiptDetection],
        totals: ReceiptTotals,
        receipt_id: str,
        ocr_available: bool,
    ) -> None:
        receipt_flags = self._receipt_flags(detections, totals, ocr_available)
        if not receipt_flags:
            return

        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self.crops_dir.mkdir(parents=True, exist_ok=True)
            created_at = datetime.now(timezone.utc).isoformat()

            receipt_file = f"{receipt_id}.jpg"
            image.save(self.root / receipt_file, "JPEG", quality=90)

            # Every detection becomes a manifest line + crop, so the exported
            # label file for this receipt is complete (missing boxes would be
            # treated as background by the trainer).
            lines: list[dict] = []
            for index, det in enumerate(detections):
                crop = self._crop(image, det.bbox)
                if crop is None:
                    continue
                crop_file = f"{receipt_id}_{det.class_name}_{index}.jpg"
                crop.save(self.crops_dir / crop_file, "JPEG", quality=95)
                lines.append(
                    {
                        "receipt_id": receipt_id,
                        "created_at": created_at,
                        "receipt_flags": receipt_flags,
                        "flags": self._detection_flags(det, ocr_available),
                        "class": det.class_name,
                        "class_id": det.class_id,
                        "confidence": round(det.confidence, 4),
                        "bbox": det.bbox,
                        "ocr_text": det.text,
                        "crop_file": f"crops/{crop_file}",
                        "receipt_file": receipt_file,
                    }
                )

            if not lines:
                # Whole-receipt flags only (no detections / total mismatch) —
                # record a receipt-level line so nothing is lost.
                lines.append(
                    {
                        "receipt_id": receipt_id,
                        "created_at": created_at,
                        "receipt_flags": receipt_flags,
                        "flags": [],
                        "class": None,
                        "class_id": None,
                        "confidence": None,
                        "bbox": None,
                        "ocr_text": None,
                        "crop_file": None,
                        "receipt_file": receipt_file,
                    }
                )

            with self.manifest_path.open("a", encoding="utf-8") as handle:
                for line in lines:
                    handle.write(json.dumps(line) + "\n")

    def _receipt_flags(
        self,
        detections: list[ReceiptDetection],
        totals: ReceiptTotals,
        ocr_available: bool,
    ) -> list[str]:
        """Whole-receipt reasons to collect: sorted flag names or empty list."""
        flags: set[str] = set()
        if not detections:
            flags.add("no_detections")
        else:
            if any(d.confidence < self.low_conf_threshold for d in detections):
                flags.add("low_conf")
            if ocr_available and any(d.text is None for d in detections):
                flags.add("ocr_empty")
        if totals.matches is False:
            flags.add("total_mismatch")
        return sorted(flags)

    def _detection_flags(
        self, det: ReceiptDetection, ocr_available: bool
    ) -> list[str]:
        """Per-box reasons this detection is worth reviewing."""
        reasons: list[str] = []
        if det.confidence < self.low_conf_threshold:
            reasons.append("low_conf")
        if ocr_available and det.text is None:
            reasons.append("ocr_empty")
        return reasons

    @staticmethod
    def _crop(image: Image.Image, bbox: list[float]) -> Image.Image | None:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        x1 = max(0, x1 - CROP_PADDING)
        y1 = max(0, y1 - CROP_PADDING)
        x2 = min(image.width, x2 + CROP_PADDING)
        y2 = min(image.height, y2 + CROP_PADDING)
        if x2 <= x1 or y2 <= y1:
            return None
        return image.crop((x1, y1, x2, y2))
