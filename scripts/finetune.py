"""Fine-tune the receipt detector on reviewed training data (V3 → V4).

Continues training from the existing weights — *transfer learning* — so the
model keeps what it already knows about the 7 classes and learns the new
labeled examples. Run this after:

    1. the collector saved flagged receipts   (automatic, via the API)
    2. you reviewed them                      (scripts/review_labels.py)
    3. you exported the dataset               (scripts/export_training_data.py)

The best weights are copied to ``model/E_Invoice_YOLO_Model_V4.pt``; point
``YOLO_MODEL_PATH`` at it to deploy, and the loop restarts.

Note: this backend pins CPU-only PyTorch, so training is slower than on a
GPU. Small datasets (a few dozen receipts) fine-tune fine in minutes.

Usage:
    python scripts/finetune.py
    python scripts/finetune.py --data storage/training/dataset/receipts.yaml \\
        --epochs 30 --imgsz 1280 --device cpu
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune the receipt detector on exported training data.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("model/E_Invoice_YOLO_Model_V3.pt"),
        help="Weights to continue from (default: %(default)s).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("storage/training/dataset/receipts.yaml"),
        help="Dataset config from export_training_data.py (default: %(default)s).",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Training epochs (default: 50)."
    )
    parser.add_argument(
        "--imgsz", type=int, default=1280, help="Training image size (default: 1280)."
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8; lower it on limited memory).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="'cpu' or '0' for the first GPU (default: cpu).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("model/E_Invoice_YOLO_Model_V4.pt"),
        help="Where to copy the best weights (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}")
    if not args.data.exists():
        sys.exit(
            f"Dataset config not found: {args.data} — run "
            "scripts/export_training_data.py first."
        )

    print(f"Fine-tuning {args.model.name} on {args.data} ...")
    from ultralytics import YOLO

    # Absolute project path — ultralytics resolves relative paths against its
    # own working directory, which may not be this script's cwd.
    project_dir = (Path.cwd() / "runs" / "train").resolve()
    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_dir),
        name="receipt_finetune",
        exist_ok=True,
    )

    candidates = sorted(project_dir.rglob("receipt_finetune/weights/best.pt"))
    if not candidates:
        sys.exit(
            "[error] training finished but no best.pt found under "
            f"{project_dir} (check the training logs above)."
        )
    best = candidates[-1]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.out)
    print(
        f"\nFine-tune complete. Best weights copied to {args.out}.\n"
        f"To deploy: set YOLO_MODEL_PATH={args.out} in .env and restart."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
