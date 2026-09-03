from __future__ import annotations

#: class_id → class name, exactly as embedded in the .pt file.
FIELD_CLASSES = {
    0: "Item",
    1: "Price",
    2: "Quantity",
    3: "TotalValue",
}

#: Public alias used by scripts/CLI tooling.
CLASS_NAMES = FIELD_CLASSES

#: Classes that belong to the line-item table region. TotalValue is the only
#: top-level field detected by V4.
LINE_ITEM_CLASSES = {"Item", "Price", "Quantity"}
