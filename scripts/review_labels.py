"""Interactive review of flagged training data (the human step of the loop).

Walks every detection the active-learning collector saved, shows its crop
(optional) and asks what to do:

    [Enter]   keep the box as-is
    <class>   change the class (name like ``Price`` or id like ``4``)
    d         delete the box
    q         quit early

After a receipt's boxes you can exclude the whole receipt (e.g. garbage OCR).
The result is written to ``<training-dir>/corrections.jsonl`` — one entry per
reviewed receipt, fully replacing its draft labels on export:

    {"receipt_id": "...", "boxes": [{"class_id": 4, "bbox": [x1, y1, x2, y2]}]}

Usage:
    python scripts/review_labels.py                    # text review
    python scripts/review_labels.py --show             # also open each crop
    python scripts/review_labels.py --receipt <id>     # review one receipt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.labels import FIELD_CLASSES  # noqa: E402

NAME_TO_ID = {name: class_id for class_id, name in FIELD_CLASSES.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review flagged training data and write corrections.jsonl.",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=Path("storage/training"),
        help="Training collector root (default: %(default)s).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open each crop in a viewer window.",
    )
    parser.add_argument(
        "--receipt",
        type=str,
        default="",
        help="Review only this receipt_id (default: all).",
    )
    return parser.parse_args()


def load_manifest(training_dir: Path) -> dict[str, list[dict]]:
    """Group manifest lines by receipt_id."""
    manifest_path = training_dir / "manifest.jsonl"
    if not manifest_path.exists():
        print(f"No manifest found at {manifest_path} — nothing to review.")
        sys.exit(0)
    grouped: dict[str, list[dict]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        grouped.setdefault(entry["receipt_id"], []).append(entry)
    return grouped


def resolve_class(raw: str) -> int | None:
    """'Price' or '4' → class id, else None."""
    raw = raw.strip()
    if raw in NAME_TO_ID:
        return NAME_TO_ID[raw]
    try:
        class_id = int(raw)
    except ValueError:
        return None
    return class_id if class_id in FIELD_CLASSES else None


def _ask(prompt: str) -> str:
    """Prompt the user; empty input (incl. piped/EOF) means 'keep as-is'."""
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return ""


def review_receipt(
    receipt_id: str, entries: list[dict], show: bool
) -> tuple[bool, list[dict]]:
    """Review one receipt → (exclude, final_boxes)."""
    print(f"\n=== Receipt {receipt_id}  ({len(entries)} boxes) ===")
    final_boxes: list[dict] = []
    for index, entry in enumerate(entries):
        crop_path = Path(entry["crop_file"]) if entry["crop_file"] else None
        print(
            f"  [{index}] {entry['class']:<14s} conf={entry['confidence']}  "
            f"bbox={entry['bbox']}  flags={entry['flags'] or entry['receipt_flags']}"
        )
        if entry.get("ocr_text"):
            print(f"         OCR: {entry['ocr_text']!r}")
        if show and crop_path:
            try:
                from PIL import Image

                Image.open(crop_path).show(title=f"{receipt_id} [{index}]")
            except Exception as exc:
                print(f"         [skip] cannot display crop: {exc}")

        action = _ask("         keep/class/d/q > ")
        if action in ("q", "quit"):
            raise KeyboardInterrupt

        if action in ("d", "delete"):
            print("         box deleted")
            continue

        class_id = resolve_class(action) if action else entry["class_id"]
        if action and class_id is None:
            print(f"         unknown class {action!r} — keeping {entry['class']}")
            class_id = entry["class_id"]
        final_boxes.append(
            {"class_id": class_id, "bbox": list(entry["bbox"])}
        )

    exclude = _ask("         exclude whole receipt? [y/N] ") in ("y", "yes")
    return exclude, final_boxes


def main() -> int:
    args = parse_args()
    grouped = load_manifest(args.training_dir)
    if args.receipt:
        grouped = {
            rid: entries
            for rid, entries in grouped.items()
            if rid == args.receipt
        }

    corrections: dict[str, dict] = {}
    try:
        for receipt_id, entries in sorted(grouped.items()):
            exclude, boxes = review_receipt(receipt_id, entries, args.show)
            if exclude:
                corrections[receipt_id] = {"boxes": []}
            else:
                corrections[receipt_id] = {"boxes": boxes}
    except KeyboardInterrupt:
        print("\n[review] interrupted — saving what was reviewed so far.")

    if not corrections:
        print("Nothing reviewed.")
        return 0

    corrections_path = args.training_dir / "corrections.jsonl"
    with corrections_path.open("w", encoding="utf-8") as handle:
        for receipt_id, entry in corrections.items():
            handle.write(
                json.dumps({"receipt_id": receipt_id, **entry}) + "\n"
            )
    kept = sum(1 for e in corrections.values() if e["boxes"])
    print(
        f"\n[review] wrote {len(corrections)} receipts to {corrections_path} "
        f"({kept} kept, {len(corrections) - kept} excluded)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
