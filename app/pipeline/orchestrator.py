"""Pipeline Orchestrator for executing document processing stages sequentially."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from app.pipeline.base import PipelineContext, PipelineStage
from app.schemas.receipt import ReceiptAnalysisResponse


class DocumentPipelineOrchestrator:
    """Orchestrates a sequence of pipeline stages for receipt document processing."""

    def __init__(self, stages: Sequence[PipelineStage]) -> None:
        self.stages = list(stages)

    def execute(
        self,
        image_path: Path | str,
        receipt_id: str | None = None,
        ocr_backend: str | None = None,
    ) -> PipelineContext:
        context = PipelineContext(
            image_path=Path(image_path),
            receipt_id=receipt_id,
            ocr_backend=ocr_backend or "",
        )
        for stage in self.stages:
            context = stage.process(context)
        return context

    def analyze(
        self,
        image_path: Path | str,
        receipt_id: str | None = None,
        ocr_backend: str | None = None,
    ) -> tuple[ReceiptAnalysisResponse, Any]:
        context = self.execute(
            image_path=image_path,
            receipt_id=receipt_id,
            ocr_backend=ocr_backend,
        )
        return context.build_response(), context.annotated_image
