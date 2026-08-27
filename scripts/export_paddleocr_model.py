"""Export a trained PaddleOCR checkpoint (.pdparams) to inference format.

Usage:
    python scripts/export_paddleocr_model.py
    python scripts/export_paddleocr_model.py --checkpoint model/paddleocr/checkpoints/best_accuracy --out model/paddleocr/inference
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export PaddleOCR checkpoint (.pdparams) to optimized inference format."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("model/paddleocr/checkpoints/best_accuracy"),
        help="Path to .pdparams file prefix (default: %(default)s).",
    )
    parser.add_argument(
        "--dict-path",
        type=Path,
        default=Path("model/paddleocr/dict_khmer.txt"),
        help="Path to dictionary text file (default: %(default)s).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("model/paddleocr/config.yml"),
        help="Base config YAML file (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("model/paddleocr/inference"),
        help="Inference output directory (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint_path = args.checkpoint
    if str(checkpoint_path).endswith(".pdparams"):
        checkpoint_path = Path(str(checkpoint_path)[:-9])

    if not checkpoint_path.with_suffix(".pdparams").exists():
        sys.exit(f"[Error] Checkpoint not found: {checkpoint_path}.pdparams")
    if not args.dict_path.exists():
        sys.exit(f"[Error] Dictionary file not found: {args.dict_path}")
    if not args.config.exists():
        sys.exit(f"[Error] Config file not found: {args.config}")

    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        print("[*] Cloning PaddleOCR export tools...")
        clone_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/PaddlePaddle/PaddleOCR.git",
            tmpdir,
        ]
        subprocess.run(clone_cmd, check=True)

        print("[*] Exporting model to inference format...")
        export_cmd = [
            sys.executable,
            f"{tmpdir}/tools/export_model.py",
            "-c",
            str(args.config.resolve()),
            "-o",
            f"Global.pretrained_model={checkpoint_path.resolve()}",
            f"Global.character_dict_path={args.dict_path.resolve()}",
            "Global.use_space_char=True",
            "Global.max_text_length=80",
            "Global.use_gpu=False",
            f"Global.save_inference_dir={args.out.resolve()}",
        ]
        subprocess.run(export_cmd, check=True)

    print(f"\n[Success] Model successfully exported to: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
