"""Generate thesis figures from metrics.json (matplotlib, Agg backend)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(
    "/home/mondolreal/Mondol2.0/FastAPI/KhmerDoc-Ai/backend/academic/thesis/figures"
)
METRICS = OUT.parent / "metrics.json"


def detection_figure(m: dict) -> Path:
    pc = m["detection"]["per_class"]
    names = list(pc.keys())
    vals = [pc[n] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, vals, color="#4c72b0")
    ax.set_ylabel("mAP@50")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class detection performance (YOLOv11)")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    p = OUT / "fig_detection_map.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def ocr_figure(m: dict) -> Path | None:
    ocr = m.get("ocr", {})
    if not ocr:
        return None
    engines = list(ocr.keys())
    fields = sorted({f for e in engines for f in ocr[e]})
    if not fields:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    import numpy as np

    x = np.arange(len(fields))
    for i, e in enumerate(engines):
        vals = [ocr[e].get(f, {}).get("CER", 0.0) for f in fields]
        ax.bar(x + (i - 1) * width, vals, width, label=e)
    ax.set_ylabel("CER")
    ax.set_xticks(x)
    ax.set_xticklabels(fields, rotation=30, ha="right")
    ax.set_title("Character Error Rate by engine and field (lower is better)")
    ax.legend()
    plt.tight_layout()
    p = OUT / "fig_ocr_cer.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> None:
    m = json.loads(METRICS.read_text())
    produced = []
    if m.get("detection", {}).get("per_class"):
        produced.append(detection_figure(m))
    o = ocr_figure(m)
    if o:
        produced.append(o)
    print("wrote:", *[str(p) for p in produced])


if __name__ == "__main__":
    main()
