from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from app.pipeline.base import PipelineContext
from app.pipeline.orchestrator import DocumentPipelineOrchestrator
from app.pipeline.stages.detection import DetectionAndOcrStage
from app.pipeline.stages.field_picker import FieldExtractorStage
from app.pipeline.stages.rectification import RectificationStage
from app.pipeline.stages.spatial_table import SpatialTableStage
from app.pipeline.stages.totals_validation import TotalsValidationStage
from app.pipeline.stages.vlm_fallback import VlmFallbackStage
from app.schemas.receipt import (
    ReceiptAnalysisResponse,
    ReceiptDetection,
    ReceiptField,
    ReceiptLineItem,
    ReceiptTotals,
)
from app.services.imaging import jpeg_bytes
from app.services.ocr import OcrEngine
from app.services.training import TrainingCollector


class ReceiptAnalyzer:
    """Loads YOLO lazily and orchestrates the modular pipeline to analyze receipt images."""

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.25,
        default_backend: str = "hybrid",
        paddle_model_dir: Path | str = "model/paddleocr/inference",
        paddle_dict_path: Path | str = "model/paddleocr/dict_khmer.txt",
        nextspell_username: str = "",
        nextspell_secret_key: str = "",
        preprocess: bool = True,
        training_dir: Path | str = "storage/training",
        training_enabled: bool = True,
        low_conf_threshold: float = 0.6,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.preprocess = preprocess
        self.low_conf_threshold = low_conf_threshold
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
            default_backend=default_backend,
            paddle_model_dir=paddle_model_dir,
            paddle_dict_path=paddle_dict_path,
            nextspell_username=nextspell_username,
            nextspell_secret_key=nextspell_secret_key,
        )
        self._model = None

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

    def ocr_available(self) -> bool:
        return self.ocr.available

    def active_ocr_backend(self) -> str:
        return self.ocr.backend_name

    def analyze(
        self,
        image_path: Path | str,
        *,
        receipt_id: str | None = None,
        ocr_backend: str | None = None,
    ) -> ReceiptAnalysisResponse:
        """Analyze a receipt image and return the structured response."""
        response, _ = self._analyze_parts(
            image_path, receipt_id=receipt_id, ocr_backend=ocr_backend
        )
        return response

    def analyze_with_artifacts(
        self,
        image_path: Path | str,
        *,
        receipt_id: str | None = None,
        ocr_backend: str | None = None,
    ) -> tuple[ReceiptAnalysisResponse, bytes]:
        """Analyze and also return the annotated image as JPEG bytes."""
        response, annotated = self._analyze_parts(
            image_path, receipt_id=receipt_id, ocr_backend=ocr_backend
        )
        return response, jpeg_bytes(annotated)

    def _analyze_parts(
        self,
        image_path: Path | str,
        *,
        receipt_id: str | None = None,
        ocr_backend: str | None = None,
    ) -> tuple[ReceiptAnalysisResponse, np.ndarray]:
        orchestrator = DocumentPipelineOrchestrator(
            stages=[
                RectificationStage(preprocess_enabled=self.preprocess),
                DetectionAndOcrStage(
                    yolo_model=self.model,
                    confidence_threshold=self.confidence_threshold,
                    ocr_engine=self.ocr,
                ),
                FieldExtractorStage(),
                SpatialTableStage(),
                TotalsValidationStage(),
                VlmFallbackStage(low_conf_threshold=self.low_conf_threshold),
            ]
        )

        context = orchestrator.execute(
            image_path=image_path,
            receipt_id=receipt_id,
            ocr_backend=ocr_backend,
        )

        if self.training is not None and context.processed_image is not None:
            self.training.record(
                context.processed_image,
                context.detections,
                context.totals,
                receipt_id or "",
                ocr_available=context.ocr_available,
            )

        response = context.build_response()
        if context.processed_image is not None:
            response.processed_image_data_url = self._processed_preview_data_url(
                context.processed_image
            )
        annotated = (
            context.annotated_image
            if context.annotated_image is not None
            else np.zeros((100, 100, 3), dtype=np.uint8)
        )
        return response, annotated

    @staticmethod
    def _processed_preview_data_url(image: Image.Image, max_edge: int = 1600) -> str:
        """Encode a bounded JPEG preview of the image used for detection."""
        preview = image.convert("RGB").copy()
        preview.thumbnail((max_edge, max_edge))
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=82, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    # -- Helper delegates kept for backward compatibility with existing tests --
    def _build_line_items(
        self, detections: list[ReceiptDetection]
    ) -> list[ReceiptLineItem]:
        ctx = PipelineContext(image_path=Path("dummy"))
        ctx.detections = detections
        ctx = SpatialTableStage().process(ctx)
        return ctx.line_items

    @staticmethod
    def _cluster_rows(cells: list[ReceiptDetection]) -> list[list[ReceiptDetection]]:
        return SpatialTableStage.cluster_cells_into_rows(cells)

    @staticmethod
    def _dedupe_items(items: list[ReceiptLineItem]) -> list[ReceiptLineItem]:
        return SpatialTableStage._dedupe_items(items)

    @staticmethod
    def _finalize_items(items: list[ReceiptLineItem]) -> list[ReceiptLineItem]:
        return SpatialTableStage._finalize_items(items)

    def _pick_field(
        self, detections: list[ReceiptDetection], class_name: str
    ) -> ReceiptField:
        return FieldExtractorStage()._pick_field(detections, class_name)

    def _pick_invoice_number(self, detections: list[ReceiptDetection]) -> ReceiptField:
        return FieldExtractorStage()._pick_invoice_number(detections)

    def _pick_date(
        self, detections: list[ReceiptDetection]
    ) -> tuple[ReceiptField, str | None]:
        return FieldExtractorStage()._pick_date(detections)

    def _compute_totals(
        self, total_field: ReceiptField, line_items: list[ReceiptLineItem]
    ) -> ReceiptTotals:
        ctx = PipelineContext(image_path=Path("dummy"))
        ctx.total_value = total_field
        ctx.line_items = line_items
        ctx = TotalsValidationStage().process(ctx)
        return ctx.totals
