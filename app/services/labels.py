"""Canonical class mapping for the YOLOv11 V3 receipt detector.

Single source of truth for the 7 classes the model was trained on, shared by
the analyzer, the CLI script, and any future tooling.
"""

#: class_id → class name, exactly as embedded in the .pt file.
FIELD_CLASSES = {
    0: "Date",
    1: "InvoiceNumber",
    2: "Item",
    3: "MerchantName",
    4: "Price",
    5: "Quantity",
    6: "TotalValue",
}

#: Public alias used by scripts/CLI tooling.
CLASS_NAMES = FIELD_CLASSES

#: Classes that belong to the line-item table region. Everything else is a
#: top-level field (Date / MerchantName / InvoiceNumber / TotalValue).
LINE_ITEM_CLASSES = {"Item", "Price", "Quantity"}
