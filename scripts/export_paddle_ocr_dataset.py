"""Export active-learning crops to a PaddleOCR fine-tuning dataset.

Reads the active-learning collector's ``manifest.jsonl`` and ``crops/``,
formats image crop paths alongside OCR ground-truth text into a ``gt.txt`` file,
and outputs a ready-to-use dataset directory for PaddleOCR (PP-OCRv4) fine-tuning:

    <out>/crop_001.jpg
    <out>/crop_002.jpg
    ...
    <out>/gt.txt                   "crop_001.jpg\tសរុប KHR 96.000"

Usage:
    python scripts/export_paddle_ocr_dataset.py
    python scripts/export_paddle_ocr_dataset.py --training-dir storage/training --out storage/training/paddle_dataset
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export active-learning crops for PaddleOCR fine-tuning.",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=Path("storage/training"),
        help="Training collector root (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="PaddleOCR dataset output dir (default: <training-dir>/paddle_dataset).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = args.training_dir / "manifest.jsonl"
    crops_dir = args.training_dir / "crops"
    out_dir = args.out or (args.training_dir / "paddle_dataset")

    if not manifest_path.exists():
        sys.exit(f"No manifest found at {manifest_path} — run the API first.")

    out_dir.mkdir(parents=True, exist_ok=True)
    gt_lines: list[str] = []
    exported_count = 0

    with open(manifest_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            entry = json.loads(line)
            receipt_id = entry.get("receipt_id", "")
            class_name = entry.get("class_name", "unknown")
            text = entry.get("text", "").strip()

            if not text:
                continue

            crop_filename = f"{receipt_id}_{class_name}_{idx}.jpg"
            src_crop = crops_dir / crop_filename

            if src_crop.exists():
                dst_crop = out_dir / crop_filename
                shutil.copy(src_crop, dst_crop)
                gt_lines.append(f"{crop_filename}\t{text}")
                exported_count += 1

    if exported_count == 0:
        sys.exit(f"[error] No crop images with text found in {crops_dir}")

    gt_file = out_dir / "gt.txt"
    gt_file.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    print(f"\nSuccessfully exported {exported_count} crops for PaddleOCR fine-tuning!")
    print(f"  Dataset Directory : {out_dir.resolve()}")
    print(f"  Ground Truth File : {gt_file.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
