"""Contract tests for the four-class YOLOv11 V4 detector."""

from app.core.config import Settings
from app.services.labels import FIELD_CLASSES, LINE_ITEM_CLASSES


def test_v4_is_the_default_model() -> None:
    settings = Settings(_env_file=None)

    assert settings.yolo_model_path.as_posix() == "model/best_v4.pt"


def test_v4_class_mapping_matches_embedded_model_labels() -> None:
    assert FIELD_CLASSES == {
        0: "Item",
        1: "Price",
        2: "Quantity",
        3: "TotalValue",
    }
    assert LINE_ITEM_CLASSES == {"Item", "Price", "Quantity"}
