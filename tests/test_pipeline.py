"""Unit tests for modular document pipeline orchestrator and context flow."""

from app.pipeline.base import PipelineContext, PipelineStage
from app.pipeline.orchestrator import DocumentPipelineOrchestrator
from app.pipeline.stages.field_picker import FieldExtractorStage
from app.pipeline.stages.totals_validation import TotalsValidationStage
from app.pipeline.stages.vlm_fallback import VlmFallbackStage
from app.schemas.receipt import ReceiptDetection


class DummyStage(PipelineStage):
    def process(self, context: PipelineContext) -> PipelineContext:
        context.metadata["dummy"] = True
        return context


def test_pipeline_orchestrator():
    orchestrator = DocumentPipelineOrchestrator(
        stages=[
            DummyStage(),
            FieldExtractorStage(),
            TotalsValidationStage(),
            VlmFallbackStage(low_conf_threshold=0.6),
        ]
    )

    ctx = PipelineContext(image_path="dummy.jpg")
    ctx.detections = [
            ReceiptDetection(
                class_name="TotalValue",
                class_id=3,
                confidence=0.9,
                bbox=[10, 10, 50, 50],
                text="USD 10.00",
            ),
    ]

    for stage in orchestrator.stages:
        ctx = stage.process(ctx)

    assert ctx.metadata.get("dummy") is True
    assert ctx.total_value.value == "USD 10.00"
    assert ctx.totals.total_value == 10.00
    assert ctx.metadata.get("vlm_fallback_triggered") is False


def test_response_exposes_preprocessing_metadata():
    ctx = PipelineContext(image_path="dummy.jpg")
    ctx.metadata["preprocessing"] = {
        "perspective_warped": False,
        "deskew_angle": -2.5,
        "scale": 1.2,
        "contrast": True,
        "trimmed": False,
    }

    response = ctx.build_response()

    assert response.preprocessing.deskew_angle == -2.5
    assert response.preprocessing.scale == 1.2
    assert response.preprocessing.contrast is True
