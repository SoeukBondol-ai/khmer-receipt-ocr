"""Unit tests for SpatialTableStage 2D table parsing."""

from app.pipeline.base import PipelineContext
from app.pipeline.stages.spatial_table import SpatialTableStage
from app.schemas.receipt import ReceiptDetection


def test_spatial_table_clustering():
    stage = SpatialTableStage(vertical_overlap_threshold=0.4)

    # Simulated detections in reading order with multi-line item
    cells = [
        ReceiptDetection(
            class_name="Item",
            class_id=2,
            confidence=0.9,
            bbox=[10, 100, 150, 120],
            text="Ice Coffee",
        ),
        ReceiptDetection(
            class_name="Price",
            class_id=4,
            confidence=0.85,
            bbox=[200, 100, 250, 120],
            text="2.50",
        ),
        ReceiptDetection(
            class_name="Quantity",
            class_id=5,
            confidence=0.8,
            bbox=[160, 100, 180, 120],
            text="1",
        ),
        # Second row: item description spans multi-line vertically on same row band
        ReceiptDetection(
            class_name="Item",
            class_id=2,
            confidence=0.95,
            bbox=[10, 150, 150, 170],
            text="Khmer Green Tea",
        ),
        ReceiptDetection(
            class_name="Item",
            class_id=2,
            confidence=0.90,
            bbox=[10, 171, 150, 190],
            text="With Milk",
        ),
        ReceiptDetection(
            class_name="Price",
            class_id=4,
            confidence=0.88,
            bbox=[200, 155, 250, 180],
            text="1.95",
        ),
    ]

    ctx = PipelineContext(image_path="dummy.jpg")
    ctx.detections = cells

    res_ctx = stage.process(ctx)

    assert len(res_ctx.line_items) == 2
    assert res_ctx.line_items[0].name == "Ice Coffee"
    assert res_ctx.line_items[0].price == "2.50"
    assert res_ctx.line_items[0].line_total == 2.50

    assert "Khmer Green Tea" in res_ctx.line_items[1].name
    assert "With Milk" in res_ctx.line_items[1].name
    assert res_ctx.line_items[1].price == "1.95"
