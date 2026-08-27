"""Crop bounding boxes from a Roboflow dataset for OCR fine-tuning.

Reads a Roboflow dataset in YOLO format (train, valid, test splits),
crops each detected field bounding box, and saves the cropped image alongside
its class name for OCR ground-truth labeling and PaddleOCR/EasyOCR fine-tuning.

Usage:
    python scripts/crop_roboflow_dataset.py --dataset-dir /path/to/roboflow_dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop bounding boxes from Roboflow YOLO dataset for OCR fine-tuning.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("storage/roboflow_dataset"),
        help="Path to downloaded Roboflow dataset folder (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("storage/training/roboflow_crops"),
        help="Where to save cropped images and manifest (default: %(default)s).",
    )
    return parser.parse_args()


CLASS_NAMES = {
    0: "Date",
    1: "InvoiceNumber",
    2: "Item",
    3: "MerchantName",
    4: "Price",
    5: "Quantity",
    6: "TotalValue",
}


def yolo_to_xyxy(
    x_center: float, y_center: float, w: float, h: float, img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """Convert normalized YOLO bounding box (0-1) to pixel coordinates (x1, y1, x2, y2)."""
    box_w = w * img_w
    box_h = h * img_h
    x1 = int(max(0, (x_center * img_w) - (box_w / 2)))
    y1 = int(max(0, (y_center * img_h) - (box_h / 2)))
    x2 = int(min(img_w, (x_center * img_w) + (box_w / 2)))
    y2 = int(min(img_h, (y_center * img_h) + (box_h / 2)))
    return x1, y1, x2, y2


def main() -> int:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    out_dir = args.out.resolve()

    splits = ["train", "valid", "test"]
    out_dir.mkdir(parents=True, exist_ok=True)

    total_crop_count = 0
    manifest_lines = ["filename\tclass_name\tsplit\toriginal_image"]

    for split in splits:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            continue

        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"

        if not images_dir.exists() or not labels_dir.exists():
            continue

        image_files = (
            list(images_dir.glob("*.jpg"))
            + list(images_dir.glob("*.png"))
            + list(images_dir.glob("*.jpeg"))
        )
        print(
            f"[{split.upper()}] Found {len(image_files)} receipt images in {images_dir}"
        )

        split_crop_count = 0
        for img_path in image_files:
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue

            try:
                with Image.open(img_path) as img:
                    img_w, img_h = img.size

                    with open(label_path, "r", encoding="utf-8") as f_label:
                        for idx, line in enumerate(f_label):
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue

                            class_id = int(parts[0])
                            x_c, y_c, w, h = (float(v) for v in parts[1:5])
                            class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")

                            x1, y1, x2, y2 = yolo_to_xyxy(x_c, y_c, w, h, img_w, img_h)
                            if x2 <= x1 or y2 <= y1:
                                continue

                            # Add 4px padding around crop for OCR edge safety
                            crop_x1 = max(0, x1 - 4)
                            crop_y1 = max(0, y1 - 4)
                            crop_x2 = min(img_w, x2 + 4)
                            crop_y2 = min(img_h, y2 + 4)

                            crop = img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                            crop_filename = (
                                f"{split}_{img_path.stem}_{class_name}_{idx}.jpg"
                            )
                            crop_save_path = out_dir / crop_filename
                            crop.save(crop_save_path, quality=95)

                            manifest_lines.append(
                                f"{crop_filename}\t{class_name}\t{split}\t{img_path.name}"
                            )
                            split_crop_count += 1
                            total_crop_count += 1
            except Exception as exc:
                print(f"  [warning] Skipping {img_path.name}: {exc}")

        print(f"  -> Cropped {split_crop_count} boxes for split {split}")

    manifest_file = out_dir / "crops_manifest.tsv"
    manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print("\n========================================================")
    print(f"Successfully cropped TOTAL {total_crop_count} real receipt field boxes!")
    print(f"  Cropped Images Directory : {out_dir}")
    print(f"  Manifest TSV File        : {manifest_file}")
    print("========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
