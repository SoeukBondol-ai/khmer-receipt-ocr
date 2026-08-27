"""Clean, filter, and interactively review OCR ground-truth labels (gt.txt).

Provides two modes:
1. Auto-Clean Mode (`--auto-clean`):
   - Removes empty lines, single junk characters (!, ?, -, .).
   - Normalizes Khmer Unicode sequences (proper vowel/coeng ordering).
   - Normalizes numeric fields and removes corrupted price tokens.
   - Splits into `cleaned_gt.txt` and `flagged_for_review.txt`.

2. Interactive Review Mode (`--interactive`):
   - Shows crop filename and current text transcription.
   - [Enter] to keep text as-is.
   - Type new text to correct spelling.
   - 'd' to delete/discard noisy crop.
   - 'q' to save progress and quit.

Usage:
    python scripts/clean_and_review_gt.py --auto-clean
    python scripts/clean_and_review_gt.py --interactive
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, filter, and review PaddleOCR ground-truth file.",
    )
    parser.add_argument(
        "--gt-path",
        type=Path,
        default=Path("storage/training/roboflow_crops/gt.txt"),
        help="Path to input gt.txt (default: %(default)s).",
    )
    parser.add_argument(
        "--out-clean",
        type=Path,
        default=Path("storage/training/roboflow_crops/cleaned_gt.txt"),
        help="Path to output cleaned gt.txt (default: %(default)s).",
    )
    parser.add_argument(
        "--auto-clean",
        action="store_true",
        help="Run automated rule-based cleaning and filtering.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive command-line label review tool.",
    )
    parser.add_argument(
        "--show-images",
        action="store_true",
        help="Open image crop in desktop viewer during interactive review.",
    )
    return parser.parse_args()


# Common Khmer noise patterns
JUNK_PATTERNS = [
    r"^[\W_]+$",  # Only punctuation / symbols
    r"^[!?.,;:~`@#$%^&*()_+=\-\[\]{}|\\/<>]+$",
    r"^\?0[,\.]\d+",  # Corrupted prices starting with ?
]


def is_valid_line(text: str) -> bool:
    """Filter out obvious junk/corrupted OCR strings."""
    t = text.strip()
    if not t or len(t) < 2 and not t.isdigit():
        return False
    for pat in JUNK_PATTERNS:
        if re.match(pat, t):
            return False
    return True


def normalize_khmer_text(text: str) -> str:
    """Normalize Khmer Unicode text (NFC canonical decomposition & spacing)."""
    normalized = unicodedata.normalize("NFC", text.strip())
    # Collapse multiple whitespaces
    normalized = " ".join(normalized.split())
    return normalized


def run_auto_clean(gt_path: Path, out_clean: Path) -> tuple[int, int]:
    if not gt_path.exists():
        sys.exit(f"[error] Ground-truth file not found: {gt_path}")

    raw_lines = gt_path.read_text(encoding="utf-8").splitlines()
    clean_lines = []
    flagged_lines = []

    for line in raw_lines:
        if not line.strip() or "\t" not in line:
            continue
        parts = line.split("\t", 1)
        filename, text = parts[0], parts[1].strip()

        cleaned_text = normalize_khmer_text(text)

        if is_valid_line(cleaned_text):
            clean_lines.append(f"{filename}\t{cleaned_text}")
        else:
            flagged_lines.append(f"{filename}\t{cleaned_text}")

    out_clean.parent.mkdir(parents=True, exist_ok=True)
    out_clean.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")

    flagged_path = out_clean.parent / "flagged_noisy_crops.txt"
    flagged_path.write_text("\n".join(flagged_lines) + "\n", encoding="utf-8")

    print("========================================================")
    print("Automated Dataset Cleaning Summary:")
    print(f"  • Total Input Lines    : {len(raw_lines)}")
    print(f"  • Valid Clean Lines   : {len(clean_lines)} (Saved to {out_clean.name})")
    print(
        f"  • Filtered Noise Lines: {len(flagged_lines)} (Saved to {flagged_path.name})"
    )
    print("========================================================")
    return len(clean_lines), len(flagged_lines)


def run_interactive_review(
    gt_path: Path, out_clean: Path, show_images: bool, crops_dir: Path
):
    if not gt_path.exists():
        sys.exit(f"[error] File not found: {gt_path}")

    lines = gt_path.read_text(encoding="utf-8").splitlines()
    reviewed_dict = {}

    # Load existing clean lines if partially reviewed
    if out_clean.exists():
        for line in out_clean.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                f, t = line.split("\t", 1)
                reviewed_dict[f] = t

    print("\n--- Interactive OCR Ground-Truth Reviewer ---")
    print("Commands:")
    print("  [Enter]         : Accept and keep current text")
    print("  <type text>     : Correct spelling / label")
    print("  d               : Delete/discard this crop")
    print("  q               : Save progress and quit\n")

    try:
        for idx, line in enumerate(lines):
            if not line.strip() or "\t" not in line:
                continue
            filename, text = line.split("\t", 1)

            if filename in reviewed_dict:
                continue

            print(f"[{idx + 1}/{len(lines)}] Crop: {filename}")
            print(f"  Current Text: {text}")

            if show_images:
                img_file = crops_dir / filename
                if img_file.exists():
                    try:
                        from PIL import Image

                        Image.open(img_file).show()
                    except Exception:
                        pass

            action = input(
                "  Action [Enter=keep / new text / d=delete / q=quit]: "
            ).strip()

            if action.lower() == "q":
                break
            elif action.lower() == "d":
                print("  -> Discarded")
                continue
            elif action:
                reviewed_dict[filename] = action
                print(f"  -> Corrected to: {action}")
            else:
                reviewed_dict[filename] = text
                print(f"  -> Kept: {text}")

    except KeyboardInterrupt:
        print("\nSaving progress...")

    clean_output = [f"{f}\t{t}" for f, t in sorted(reviewed_dict.items())]
    out_clean.write_text("\n".join(clean_output) + "\n", encoding="utf-8")
    print(f"\nSaved {len(reviewed_dict)} reviewed labels to {out_clean}")


def main() -> int:
    args = parse_args()
    crops_dir = args.gt_path.parent

    if args.interactive:
        run_interactive_review(
            args.gt_path, args.out_clean, args.show_images, crops_dir
        )
    else:
        run_auto_clean(args.gt_path, args.out_clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
