"""Run the custom YOLOv11 (V3) receipt detector and store linked artifacts.

The V3 model detects 7 hierarchical receipt classes:
    0 Date  1 InvoiceNumber  2 Item  3 MerchantName  4 Price  5 Quantity  6 TotalValue

Every run produces a *paired* set of artifacts that share one ``receipt_id``
(a UUID), so the annotated image and its JSON always "attach" to each other:

    storage/detections/<receipt_id>_annotated.jpg   bounding boxes drawn
    storage/detections/<receipt_id>.json            machine-readable results

In the bucket both live under the same folder prefix
``e-invoice/<receipt_id>/annotated.jpg`` + ``result.json``, and the JSON
embeds the image key/URL — so either artifact can always find its partner.

Usage:
    python scripts/detect_receipt.py --image test_receipt.jpg
    python scripts/detect_receipt.py \\
        --image storage/preprocessed/receipt_0001.png --conf 0.50
    python scripts/detect_receipt.py --image test_receipt.jpg --show --upload

Bucket upload only happens when BUCKET_NAME (and optionally the keys /
endpoint) are configured in .env — see the ``--bucket`` section at the end of
``.env.sample``. Any S3-compatible store works: AWS S3, GCS (via HMAC keys),
MinIO, Cloudflare R2, etc. Requires ``boto3``: ``uv add boto3``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Allow running as `python scripts/detect_receipt.py` from the backend root
# while importing the shared app services (labels, storage, imaging).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from app.services.imaging import jpeg_bytes  # noqa: E402
from app.services.labels import CLASS_NAMES  # noqa: E402
from app.services.storage import BucketStorage  # noqa: E402

DEFAULT_MODEL = Path("model/E_Invoice_YOLO_Model_V3.pt")
DEFAULT_CONFIDENCE = 0.50
OUTPUT_DIR = Path("storage/detections")

# Bucket configuration (see .env.sample). Upload is skipped unless BUCKET_NAME is set.
STORAGE = BucketStorage(
    bucket_name=os.getenv("BUCKET_NAME", "").strip(),
    region=os.getenv("BUCKET_REGION", "").strip() or None,
    endpoint_url=os.getenv("BUCKET_ENDPOINT_URL", "").strip() or None,
    prefix=os.getenv("BUCKET_PREFIX", "e-invoice").strip(),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect receipt layout fields with the custom YOLOv11 V3 model.",
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to a receipt image (e.g. test_receipt.jpg).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the trained YOLO weights (default: %(default)s).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Confidence threshold (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for annotated image + JSON (default: %(default)s).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also open the annotated image in a viewer window.",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload annotated image + JSON to the bucket (requires BUCKET_NAME).",
    )
    return parser.parse_args()


def load_model(model_path: Path) -> YOLO:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path.absolute()}. "
            "Train/export the V3 weights or pass --model."
        )
    model = YOLO(str(model_path))
    actual = dict(model.names)
    # Warn early if the model wasn't trained with the expected class set.
    if actual != CLASS_NAMES:
        print(
            f"[warn] model.names ({sorted(actual)}) differ from the expected "
            f"7-class set ({sorted(CLASS_NAMES)}). Using model.names."
        )
    return model


def run_detection(
    model: YOLO, image_path: Path, conf: float
) -> tuple[np.ndarray, list[dict], int, int]:
    """Inference → (annotated RGB image, detections, width, height)."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]

    result = model(str(image_path), conf=conf)[0]

    detections: list[dict] = []
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            class_id = int(box.cls[0])
            x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": result.names.get(class_id, "unknown"),
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "bbox_xywh": {
                        "x": round(x1, 1),
                        "y": round(y1, 1),
                        "width": round(x2 - x1, 1),
                        "height": round(y2 - y1, 1),
                    },
                }
            )

    # result.plot() draws boxes + class/conf labels on an RGB copy.
    return result.plot(), detections, width, height


def print_detections(detections: list[dict], conf: float) -> None:
    print(f"\nDetections (conf >= {conf})")
    if not detections:
        print("  (no detections above the threshold)")
        return
    print(f"  {'class':<14s} {'conf':>6s}  {'bbox (x1, y1, x2, y2)':<32s}")
    for d in sorted(detections, key=lambda d: (d["class_id"], d["bbox"]["y1"])):
        b = d["bbox"]
        print(
            f"  {d['class_name']:<14s} {d['confidence']:>6.3f}  "
            f"({b['x1']:>7.1f}, {b['y1']:>7.1f}, {b['x2']:>7.1f}, {b['y2']:>7.1f})"
        )


def save_artifacts(
    out_dir: Path,
    receipt_id: str,
    annotated: np.ndarray,
    detections: list[dict],
    image_path: Path,
    model_path: Path,
    conf: float,
    width: int,
    height: int,
    artifacts: dict[str, str | None],
) -> tuple[Path, Path, bytes]:
    """Save the annotated image + JSON, both keyed by ``receipt_id``.

    Returns (annotated_path, json_path, json_bytes) so the caller can upload
    the same bytes to the bucket without re-encoding.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = out_dir / f"{receipt_id}_annotated.jpg"
    json_path = out_dir / f"{receipt_id}.json"

    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    payload = {
        "receipt_id": receipt_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "confidence_threshold": conf,
        "image": {
            "source_path": str(image_path),
            "width": width,
            "height": height,
        },
        "detections": detections,
        # Keys/URLs of the paired artifacts, filled in from the storage config.
        "artifacts": artifacts,
    }
    json_bytes = json.dumps(payload, indent=2).encode("utf-8")
    json_path.write_bytes(json_bytes)

    print(f"\nSaved annotated image: {annotated_path}")
    print(f"Saved detections JSON: {json_path}")
    return annotated_path, json_path, json_bytes


def main() -> int:
    args = parse_args()

    model = load_model(args.model)

    print(f"Running {Path(args.model).name} on {args.image} (conf={args.conf}) ...")
    annotated, detections, width, height = run_detection(
        model, args.image, args.conf
    )
    print_detections(detections, args.conf)

    receipt_id = uuid.uuid4().hex[:16]
    artifacts = (
        STORAGE.build_artifacts(receipt_id) if STORAGE.enabled else {}
    )
    _, _, json_bytes = save_artifacts(
        args.out,
        receipt_id,
        annotated,
        detections,
        args.image,
        args.model,
        args.conf,
        width,
        height,
        artifacts,
    )

    if args.show:
        try:
            # result.plot() image is RGB; cv2.imshow expects BGR.
            frame = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            cv2.imshow("E-Invoice Detections", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("\n[skip] no display available (headless server?).")

    if not STORAGE.enabled:
        if args.upload:
            print(
                "\n[skip] BUCKET_NAME is not set in .env — skipping upload. "
                "Files are saved locally in storage/detections/."
            )
        return 0

    uploaded = STORAGE.upload_artifacts(receipt_id, jpeg_bytes(annotated), json_bytes)
    if "error" in uploaded:
        print(f"\n[error] bucket upload failed: {uploaded['error']}")
        return 1
    print(f"\nUploaded to s3://{STORAGE.bucket_name}/{uploaded['annotated_image_key']}")
    print(f"Uploaded to s3://{STORAGE.bucket_name}/{uploaded['json_key']}")
    if uploaded["annotated_image_url"]:
        print(f"Annotated image URL: {uploaded['annotated_image_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
