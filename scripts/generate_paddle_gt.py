"""Generate PaddleOCR ground-truth file (gt.txt) using NextSpell cloud OCR.

Reads cropped field images from storage/training/roboflow_crops, OCRs them via NextSpell
(Kiri cloud) with multi-threading, and writes a clean ground-truth gt.txt file:

    crop_001.jpg\tស៊ុំបឈុតកុណ្ដាល 44,000៛
    crop_002.jpg\tប្រេងធា 1L

Usage:
    python scripts/generate_paddle_gt.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import get_settings
from app.services.ocr import OcrEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate PaddleOCR gt.txt ground-truth label file using NextSpell OCR.",
    )
    parser.add_argument(
        "--crops-dir",
        type=Path,
        default=Path("storage/training/roboflow_crops"),
        help="Directory containing cropped field images (default: %(default)s).",
    )
    parser.add_argument(
        "--out-gt",
        type=Path,
        default=Path("storage/training/roboflow_crops/gt.txt"),
        help="Output gt.txt file path (default: %(default)s).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel network worker threads (default: %(default)s).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional sample limit for testing.",
    )
    return parser.parse_args()


def ocr_single_image(ocr: OcrEngine, img_path: Path) -> tuple[str, str | None]:
    try:
        with Image.open(img_path) as img:
            xyxy = [0, 0, img.width, img.height]
            text = ocr.read_region(img, xyxy)
            if text and text.strip():
                clean_text = " ".join(text.strip().split())
                return img_path.name, clean_text
    except Exception:
        pass
    return img_path.name, None


def main() -> int:
    args = parse_args()
    crops_dir = args.crops_dir.resolve()
    out_gt = args.out_gt.resolve()

    if not crops_dir.exists():
        sys.exit(f"[error] Crops directory not found: {crops_dir}")

    image_files = sorted(list(crops_dir.glob("*.jpg")) + list(crops_dir.glob("*.png")))
    if args.max_samples:
        image_files = image_files[: args.max_samples]

    settings = get_settings()
    ocr = OcrEngine(
        nextspell_username=settings.nextspell_username,
        nextspell_secret_key=settings.nextspell_secret_key,
        tesseract_cmd=str(settings.tesseract_cmd),
    )

    print("========================================================")
    print(f"OCR Backend Mode : {ocr.backend_name.upper()}")
    print(f"Total Crop Images: {len(image_files)}")
    print(f"Parallel Threads : {args.workers}")
    print("========================================================")

    gt_dict = {}
    completed_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_file = {
            executor.submit(ocr_single_image, ocr, img_path): img_path
            for img_path in image_files
        }

        for future in as_completed(future_to_file):
            filename, text = future.result()
            completed_count += 1
            if text:
                gt_dict[filename] = text

            if completed_count % 200 == 0 or completed_count == len(image_files):
                print(
                    f"  Processed {completed_count}/{len(image_files)} crops (valid NextSpell Khmer text: {len(gt_dict)})..."
                )

    gt_lines = [
        f"{filename}\t{gt_dict[filename]}" for filename in sorted(gt_dict.keys())
    ]

    out_gt.parent.mkdir(parents=True, exist_ok=True)
    out_gt.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    print("\n========================================================")
    print("Successfully generated Authentic Khmer NextSpell Ground-Truth File!")
    print(f"  Total Valid Pairs : {len(gt_lines)}")
    print(f"  Ground-Truth File : {out_gt}")
    print("========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
