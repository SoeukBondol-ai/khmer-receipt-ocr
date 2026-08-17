from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run YOLOv11 prediction on a receipt image."
    )
    parser.add_argument(
        "--image", required=True, type=Path, help="Path to a receipt image."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("model/E_Invoice_YOLO_Model_V3.pt"),
        help="Path to the trained YOLO weights (default: %(default)s).",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Confidence threshold."
    )
    args = parser.parse_args()

    model = YOLO(str(args.model))

    results = model(str(args.image), conf=args.conf)

    for result in results:
        print(f"Image: {result.path}")
        if result.boxes is None or len(result.boxes) == 0:
            print("  (no detections)")
            continue

        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            x_min, y_min, x_max, y_max = [
                round(v, 1) for v in box.xyxy[0].tolist()
            ]
            confidence = float(box.conf[0])
            print(
                f"  {class_name:<14s} "
                f"conf={confidence:.3f}  "
                f"bbox=({x_min}, {y_min}, {x_max}, {y_max})"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
