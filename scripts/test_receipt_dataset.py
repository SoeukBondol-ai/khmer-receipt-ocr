"""Run end-to-end KhmerDoc-Ai pipeline on receipt dataset images and upload artifacts to Cloudflare R2.

Usage:
    .venv/bin/python scripts/test_receipt_dataset.py --dataset /home/mondolreal/DataSet/Receipt/train/images --limit 5 --upload
    .venv/bin/python scripts/test_receipt_dataset.py --dataset /home/mondolreal/DataSet/Receipt/train/images --limit 20 --backend hybrid --save-json storage/eval_results/dataset_evaluation_results.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Add project root to sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from app.pipeline.orchestrator import DocumentPipelineOrchestrator
from app.pipeline.stages.detection import DetectionAndOcrStage
from app.pipeline.stages.field_picker import FieldExtractorStage
from app.pipeline.stages.rectification import RectificationStage
from app.pipeline.stages.spatial_table import SpatialTableStage
from app.pipeline.stages.totals_validation import TotalsValidationStage
from app.pipeline.stages.vlm_fallback import VlmFallbackStage
from app.services.imaging import jpeg_bytes
from app.services.ocr import OcrEngine
from app.services.storage import BucketStorage
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run KhmerDoc-Ai pipeline on dataset images with Cloudflare R2 upload."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="/home/mondolreal/DataSet/Receipt/train/images",
        help="Path to receipt images folder (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="model/best_v4.pt",
        help="Path to YOLO weights (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="hybrid",
        choices=["hybrid", "kiri", "paddleocr", "nextspell", "easyocr", "darayut"],
        help="OCR backend to test (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of images to test (0 for all, default: %(default)s)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO confidence threshold (default: %(default)s)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload original image, annotated image, and JSON to Cloudflare R2 bucket.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to save full results JSON locally",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)

    if not dataset_path.exists():
        print(f"[Error] Dataset directory not found: {dataset_path}")
        return 1

    # Find image files
    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    image_paths: list[Path] = []
    for ext in image_extensions:
        image_paths.extend(dataset_path.glob(ext))

    image_paths.sort()
    total_found = len(image_paths)

    if total_found == 0:
        print(f"[Error] No image files found in: {dataset_path}")
        return 1

    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    # Initialize Bucket Storage if upload enabled
    bucket_name = os.getenv("BUCKET_NAME", "").strip()
    storage = BucketStorage(
        bucket_name=bucket_name,
        region=os.getenv("BUCKET_REGION", "auto").strip() or None,
        endpoint_url=os.getenv("BUCKET_ENDPOINT_URL", "").strip() or None,
        prefix=os.getenv("BUCKET_PREFIX", "receipts").strip(),
    )

    print("=" * 80)
    print("🚀 KhmerDoc-Ai Dataset Pipeline Evaluation & Storage")
    print(f"📁 Dataset Folder: {dataset_path}")
    print(f"📊 Total Images: {total_found} (Testing: {len(image_paths)})")
    print(f"🧠 YOLO Model: {args.model}")
    print(f"🔍 OCR Backend: {args.backend}")
    if args.upload:
        print(f"☁️  Cloudflare R2 Bucket: {bucket_name} (Prefix: {storage.prefix})")
    print("=" * 80)

    # Initialize YOLO model
    model_path = Path(args.model)
    if not model_path.exists():
        if Path("model/best.pt").exists():
            model_path = Path("model/best.pt")
            print(f"[*] Falling back to: {model_path}")
        else:
            print(f"[Error] YOLO model weights not found at: {args.model}")
            return 1

    yolo = YOLO(str(model_path))

    # Initialize OCR Engine
    ocr = OcrEngine(default_backend=args.backend)
    print(f"[*] OCR Engine Ready (Backend: {args.backend}, Available: {ocr.available})")

    # Build Pipeline Orchestrator
    orchestrator = DocumentPipelineOrchestrator(
        stages=[
            RectificationStage(preprocess_enabled=True),
            DetectionAndOcrStage(
                yolo_model=yolo,
                confidence_threshold=args.conf,
                ocr_engine=ocr,
            ),
            FieldExtractorStage(),
            SpatialTableStage(),
            TotalsValidationStage(),
            VlmFallbackStage(low_conf_threshold=0.35),
        ]
    )

    results_summary = []
    latencies = []
    total_detections_count = 0
    total_items_count = 0
    matched_totals_count = 0
    uploaded_count = 0
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print("\nProcessing images...")
    for i, img_path in enumerate(image_paths, 1):
        t0 = time.perf_counter()
        receipt_id = uuid.uuid4().hex[:16]
        try:
            ctx = orchestrator.execute(
                image_path=img_path,
                receipt_id=receipt_id,
                ocr_backend=args.backend,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)

            response = ctx.build_response()
            det_count = len(ctx.detections)
            item_count = len(ctx.line_items)
            total_detections_count += det_count
            total_items_count += item_count

            total_val = response.total_value.value if response.total_value else None
            totals_match = ctx.totals.matches if ctx.totals else None
            if totals_match is True:
                matched_totals_count += 1

            # Upload to Cloudflare R2 if requested
            artifacts_info = None
            if args.upload and storage.enabled:
                with open(img_path, "rb") as f_orig:
                    orig_bytes = f_orig.read()

                annotated_img = (
                    ctx.annotated_image
                    if ctx.annotated_image is not None
                    else np.zeros((100, 100, 3), dtype=np.uint8)
                )
                annotated_bytes = jpeg_bytes(annotated_img)
                json_bytes = response.model_dump_json(indent=2).encode("utf-8")

                artifacts_info = storage.upload_artifacts(
                    receipt_id=receipt_id,
                    annotated_jpeg=annotated_bytes,
                    result_json=json_bytes,
                    original_jpeg=orig_bytes,
                    date_str=today_str,
                )
                if "error" not in artifacts_info:
                    uploaded_count += 1

            summary_item = {
                "receipt_id": receipt_id,
                "filename": img_path.name,
                "latency_ms": round(elapsed_ms, 1),
                "detections": det_count,
                "items_count": item_count,
                "total_value": total_val,
                "total_matched": totals_match,
                "artifacts": artifacts_info,
                "items": [
                    {
                        "name": item.name,
                        "qty": item.quantity,
                        "price": item.price,
                        "total": item.line_total,
                    }
                    for item in ctx.line_items
                ],
            }
            results_summary.append(summary_item)

            match_str = "✅ Validated" if totals_match else ("❌ Mismatch" if totals_match is False else "⚠️ Unchecked")
            upload_status = "☁️ Uploaded" if (args.upload and artifacts_info and "error" not in artifacts_info) else ""

            print(
                f"[{i:02d}/{len(image_paths):02d}] {img_path.name[:26]:<26s} | "
                f"Det: {det_count:2d} | Items: {item_count:2d} | "
                f"Total: {str(total_val):<12s} | {match_str:<12s} | {upload_status:<11s} | {elapsed_ms:6.1f}ms"
            )

            # Print first line item
            if ctx.line_items:
                item0 = ctx.line_items[0]
                print(f"      └─ 🛍️  {item0.name or '(No Name)':<32s} x{item0.quantity or 1} -> {item0.price or ''}")

        except Exception as e:
            print(f"[{i:02d}/{len(image_paths):02d}] {img_path.name}: Failed -> {e}")

    # Summary Statistics
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print("\n" + "=" * 80)
    print("📈 BATCH EVALUATION SUMMARY")
    print(f"✅ Images Processed: {len(results_summary)} / {len(image_paths)}")
    print(f"⏱️  Average Latency: {avg_latency:.1f} ms per receipt")
    print(f"📦 Total Detections: {total_detections_count} (Avg: {total_detections_count / max(1, len(results_summary)):.1f}/receipt)")
    print(f"🧾 Total Line Items Structured: {total_items_count} (Avg: {total_items_count / max(1, len(results_summary)):.1f}/receipt)")
    if args.upload:
        print(f"☁️  Total Receipts Uploaded to Cloudflare R2: {uploaded_count} / {len(results_summary)}")
    print("=" * 80)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, ensure_ascii=False, indent=2)
        print(f"💾 Full results saved to: {out_path.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
