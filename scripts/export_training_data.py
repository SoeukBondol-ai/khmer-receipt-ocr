"""Export reviewed training data to YOLO (detect/OBB) or KH-FUNSD dataset formats.

Reads the active-learning collector's ``manifest.jsonl`` (draft labels),
applies any corrections from ``corrections.jsonl``, and produces:
* YOLO Detect format (standard bounding boxes)
* YOLO OBB format (oriented bounding boxes for rotated text)
* KH-FUNSD benchmark format (hierarchical layout JSON)

Usage:
    python scripts/export_training_data.py
    python scripts/export_training_data.py --format obb
    python scripts/export_training_data.py --format funsd
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from app.services.labels import FIELD_CLASSES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export reviewed training data to a YOLO or KH-FUNSD dataset.",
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
        help="Dataset output dir (default: <training-dir>/dataset).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of receipts held out for validation (default: 0.2).",
    )
    parser.add_argument(
        "--format",
        choices=["yolo", "obb", "funsd"],
        default="yolo",
        help="Output dataset format: yolo (default), obb (oriented bbox), or funsd (KH-FUNSD JSON).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the train/val split (default: 42).",
    )
    return parser.parse_args()


def _load_manifest(training_dir: Path) -> dict[str, list[dict]]:
    manifest_path = training_dir / "manifest.jsonl"
    if not manifest_path.exists():
        sys.exit(f"No manifest found at {manifest_path} — run the API first.")
    grouped: dict[str, list[dict]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        grouped.setdefault(entry["receipt_id"], []).append(entry)
    return grouped


def _load_corrections(training_dir: Path) -> dict[str, list[dict]]:
    corrections_path = training_dir / "corrections.jsonl"
    if not corrections_path.exists():
        return {}
    result: dict[str, list[dict]] = {}
    for line in corrections_path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        result[entry["receipt_id"]] = entry.get("boxes", [])
    return result


def _normalize_boxes(
    boxes: list[dict], width: int, height: int, fmt: str = "yolo"
) -> list[str]:
    lines: list[str] = []
    for box in boxes:
        class_id = box["class_id"]
        if class_id not in FIELD_CLASSES:
            continue
        x1, y1, x2, y2 = (float(v) for v in box["bbox"])

        if fmt == "obb":
            # 4 corners of rectangle normalized (tl, tr, br, bl)
            p1_x, p1_y = x1 / width, y1 / height
            p2_x, p2_y = x2 / width, y1 / height
            p3_x, p3_y = x2 / width, y2 / height
            p4_x, p4_y = x1 / width, y2 / height
            lines.append(
                f"{class_id} {p1_x:.6f} {p1_y:.6f} {p2_x:.6f} {p2_y:.6f} "
                f"{p3_x:.6f} {p3_y:.6f} {p4_x:.6f} {p4_y:.6f}"
            )
        else:
            cx = ((x1 + x2) / 2) / width
            cy = ((y1 + y2) / 2) / height
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def _export_funsd_json(
    boxes: list[dict], width: int, height: int, receipt_id: str, out_path: Path
) -> None:
    """Export annotation matching KH-FUNSD research benchmark schema."""
    form_annotations = []
    for idx, box in enumerate(boxes):
        if box["class_id"] not in FIELD_CLASSES:
            continue
        x1, y1, x2, y2 = (int(v) for v in box["bbox"])
        label = FIELD_CLASSES[box["class_id"]]
        text = box.get("text", "")

        form_annotations.append(
            {
                "id": idx,
                "box": [x1, y1, x2, y2],
                "text": text,
                "label": label,
                "words": [{"box": [x1, y1, x2, y2], "text": text}],
                "linking": [],
            }
        )

    funsd_data = {
        "document_id": receipt_id,
        "width": width,
        "height": height,
        "form": form_annotations,
    }
    out_path.write_text(json.dumps(funsd_data, indent=2), encoding="utf-8")


def _write_yaml(out_dir: Path, is_obb: bool = False) -> None:
    names = [FIELD_CLASSES[i] for i in sorted(FIELD_CLASSES)]
    yaml_path = out_dir / "receipts.yaml"
    task_comment = "# Task: YOLOv11-OBB Oriented Bounding Box\n" if is_obb else ""
    yaml_path.write_text(
        "# Auto-generated by scripts/export_training_data.py\n"
        f"{task_comment}"
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    out_dir = args.out or (args.training_dir / f"dataset_{args.format}")
    if not 0.0 < args.val_split < 1.0:
        sys.exit(f"--val-split must be between 0 and 1, got {args.val_split}")

    manifest = _load_manifest(args.training_dir)
    corrections = _load_corrections(args.training_dir)

    per_receipt: dict[str, list[dict] | None] = {}
    for receipt_id, entries in manifest.items():
        if receipt_id in corrections:
            per_receipt[receipt_id] = corrections[receipt_id] or None
        else:
            boxes = [
                {
                    "class_id": e["class_id"],
                    "bbox": list(e["bbox"]),
                    "text": e.get("text", ""),
                }
                for e in entries
                if e.get("bbox") and e["class_id"] is not None
            ]
            per_receipt[receipt_id] = boxes or None

    rng = random.Random(args.seed)
    receipt_ids = sorted(per_receipt)
    rng.shuffle(receipt_ids)
    val_count = max(1, round(len(receipt_ids) * args.val_split))
    val_ids = set(receipt_ids[:val_count])

    images_train = out_dir / "images" / "train"
    labels_train = out_dir / "labels" / "train"
    images_val = out_dir / "images" / "val"
    labels_val = out_dir / "labels" / "val"
    for directory in (images_train, labels_train, images_val, labels_val):
        directory.mkdir(parents=True, exist_ok=True)

    class_counts: dict[int, int] = {}
    exported = 0
    skipped = 0
    for receipt_id in receipt_ids:
        boxes = per_receipt[receipt_id]
        if boxes is None:
            skipped += 1
            continue
        source = args.training_dir / f"{receipt_id}.jpg"
        if not source.exists():
            print(f"[warn] missing receipt image {source} — skipping")
            skipped += 1
            continue

        image = cv2.imread(str(source))
        if image is None:
            print(f"[warn] unreadable image {source} — skipping")
            skipped += 1
            continue
        height, width = image.shape[:2]

        split = "val" if receipt_id in val_ids else "train"
        image_dir = images_val if split == "val" else images_train
        label_dir = labels_val if split == "val" else labels_train
        image_dst = image_dir / f"{receipt_id}.jpg"
        cv2.imwrite(str(image_dst), image)

        if args.format == "funsd":
            label_dst = label_dir / f"{receipt_id}.json"
            _export_funsd_json(boxes, width, height, receipt_id, label_dst)
        else:
            label_dst = label_dir / f"{receipt_id}.txt"
            label_lines = _normalize_boxes(boxes, width, height, fmt=args.format)
            label_dst.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        for box in boxes:
            class_counts[box["class_id"]] = class_counts.get(box["class_id"], 0) + 1
        exported += 1

    if args.format != "funsd":
        _write_yaml(out_dir, is_obb=(args.format == "obb"))

    print(f"\nExported {exported} receipts in '{args.format}' format to {out_dir}")
    print(
        f"  train: {exported - len(val_ids & set(per_receipt))}  "
        f"val: {len(val_ids & set(per_receipt))}  (skipped {skipped})"
    )
    print("  boxes per class:")
    for class_id in sorted(class_counts):
        print(f"    {FIELD_CLASSES[class_id]:<14s} {class_counts[class_id]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
