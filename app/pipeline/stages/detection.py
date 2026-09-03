from __future__ import annotations

from typing import Any

import numpy as np

from app.pipeline.base import PipelineContext, PipelineStage
from app.schemas.receipt import ReceiptDetection
from app.services.imaging import blank_image
from app.services.labels import FIELD_CLASSES
from app.services.ocr import OcrEngine


class DetectionAndOcrStage(PipelineStage):
    """Executes YOLO layout detection and crops boxes for OCR reading."""

    def __init__(
        self,
        yolo_model: Any,
        confidence_threshold: float = 0.25,
        ocr_engine: OcrEngine | None = None,
    ) -> None:
        self.yolo_model = yolo_model
        self.confidence_threshold = confidence_threshold
        self.ocr_engine = ocr_engine

    def process(self, context: PipelineContext) -> PipelineContext:
        image = context.processed_image or context.original_image
        if image is None:
            raise ValueError(
                "No image available in PipelineContext for detection stage."
            )

        results = self.yolo_model(np.asarray(image), conf=self.confidence_threshold)
        if (
            results
            and results[0].boxes is not None
            and len(results[0].boxes) == 0
            and self.confidence_threshold >= 0.15
        ):
            fallback_results = self.yolo_model(np.asarray(image), conf=0.15)
            if (
                fallback_results
                and fallback_results[0].boxes is not None
                and len(fallback_results[0].boxes) > 0
            ):
                context.metadata.setdefault("detection_fallback", True)
                context.metadata["detection_original_conf"] = self.confidence_threshold
                context.metadata["detection_fallback_conf"] = 0.15
                results = fallback_results

        if not results:
            context.detections = []
            context.annotated_image = blank_image(image.width, image.height)
            return context

        result = results[0]
        context.annotated_image = result.plot()

        if result.boxes is None or len(result.boxes) == 0:
            context.detections = []
            return context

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

        backend = context.ocr_backend or (
            self.ocr_engine.backend_name if self.ocr_engine else ""
        )
        if self.ocr_engine and self.ocr_engine.is_backend_available(backend):
            texts = self.ocr_engine.read_regions(
                image,
                [b[3] for b in boxes],
                class_names=[b[0] for b in boxes],
                backend=backend,
            )
            context.ocr_available = True
            context.ocr_backend = backend
        else:
            texts = [None] * len(boxes)
            context.ocr_available = False
            context.ocr_backend = "none"

        context.detections = [
            ReceiptDetection(
                class_name=class_name,
                class_id=class_id,
                confidence=confidence,
                bbox=bbox,
                text=text,
            )
            for (class_name, class_id, confidence, bbox), text in zip(boxes, texts)
        ]

        return context
