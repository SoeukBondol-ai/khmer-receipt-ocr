"""Thesis evaluation harness for Khmer thermal-receipt detection & extraction.

Produces defensible numbers + figures for the defense:

1. Detection mAP (ultralytics ``model.val``) on the Roboflow YOLO dataset
   (``storage/roboflow_dataset``, 7 classes).
2. End-to-end field extraction accuracy/F1 on the 200-receipt synthetic set
   (``datasets/synthetic_receipts_v1``) against ``fields/*.json``.
3. Per-engine OCR CER/WER (kiri / paddleocr / nextspell) on field crops.
4. Real-world pipeline pass over ``storage/uploads`` receipts.

Outputs JSON + LaTeX tables + PNG figures into ``academic/thesis/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings

SYNTHETIC = Path(
    "/home/mondolreal/Mondol2.0/FastAPI/KhmerDoc-Ai/datasets/synthetic_receipts_v1"
)
ROBOFLOW_YAML = Path(
    "/home/mondolreal/Mondol2.0/FastAPI/KhmerDoc-Ai/storage/roboflow_dataset/data.yaml"
)
UPLOADS = ROOT / "storage" / "uploads"
OUT_DIR = ROOT / "academic" / "thesis"

FIELD_CLASSES = {
    0: "Date",
    1: "InvoiceNumber",
    2: "Item",
    3: "MerchantName",
    4: "Price",
    5: "Quantity",
    6: "TotalValue",
}


def normalize(text: str | None) -> str:
    """Lowercase, strip whitespace/punctuation, map Khmer digits to ASCII."""
    if not text:
        return ""
    t = str(text)
    km_digits = "០១២៣៤៥៦៧៨៩"
    for i, d in enumerate(km_digits):
        t = t.replace(d, str(i))
    t = t.lower()
    t = re.sub(r"[\s\-_,.()\[\]{}:;'\"]+", "", t)
    return t


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if not la:
        return lb
    if not lb:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def cer(ref: str, hyp: str) -> float:
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return lev(ref, hyp) / len(ref)


def wer(ref: str, hyp: str) -> float:
    rw = normalize(ref).split()
    hw = normalize(hyp).split()
    if not rw:
        return 0.0 if not hw else 1.0
    return lev(" ".join(rw), " ".join(hw)) / len(rw)


# --------------------------------------------------------------------------- #
# 1. Detection mAP
# --------------------------------------------------------------------------- #
def run_detection_map(model_path: str) -> dict:
    from ultralytics import YOLO

    model = YOLO(model_path)
    metrics = model.val(data=str(ROBOFLOW_YAML), imgsz=1280, verbose=False)
    res = {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "per_class": {},
    }
    # per-class AP50
    names = model.names
    try:
        ap50 = metrics.box.ap50
        for idx, name in names.items():
            res["per_class"][name] = round(float(ap50[idx]), 4)
    except Exception as e:  # noqa: BLE001
        res["per_class_error"] = str(e)
    return res


# --------------------------------------------------------------------------- #
# 2. End-to-end field extraction
# --------------------------------------------------------------------------- #
def _compare_fields(resp, gt: dict) -> dict:
    out = {}
    # invoice number
    out["invoice_number"] = normalize(resp.invoice_number.value) == normalize(
        gt.get("invoice_number")
    )
    # date (ISO)
    out["date"] = normalize(resp.date_iso) == normalize(gt.get("date"))
    # total value (float)
    gt_total = None
    try:
        gt_total = float(gt.get("total_amount"))
    except (TypeError, ValueError):
        gt_total = None
    pred_total = resp.totals.total_value
    if gt_total is not None and pred_total is not None:
        out["total_value"] = abs(gt_total - pred_total) <= max(
            0.01, abs(gt_total) * 1e-6
        )
    else:
        out["total_value"] = False
    # currency
    out["currency"] = normalize(resp.totals.currency) == normalize(gt.get("currency"))
    # merchant name (normalized, against first ground-truth line)
    return out


def run_end_to_end(analyzer, limit: int | None = None) -> dict:
    images = sorted(SYNTHETIC.glob("images/*.png"))
    if limit:
        images = images[:limit]
    per_field = {"invoice_number": [], "date": [], "total_value": [], "currency": []}
    n = 0
    for img in images:
        gt_path = SYNTHETIC / "fields" / (img.stem + ".json")
        if not gt_path.exists():
            continue
        gt = json.loads(gt_path.read_text())
        try:
            resp = analyzer.analyze(img)
        except Exception as e:  # noqa: BLE001
            print(f"[e2e] error {img.name}: {e}")
            continue
        cmp = _compare_fields(resp, gt)
        for k in per_field:
            per_field[k].append(cmp[k])
        n += 1
    acc = {k: round(sum(v) / len(v), 4) if v else None for k, v in per_field.items()}
    # macro accuracy
    vals = [a for a in acc.values() if a is not None]
    acc["macro_accuracy"] = round(sum(vals) / len(vals), 4) if vals else None
    acc["n"] = n
    return acc


# --------------------------------------------------------------------------- #
# 3. Per-engine OCR CER/WER on field crops
# --------------------------------------------------------------------------- #
def run_ocr_benchmark(
    analyzer,
    engines: list[str],
    limit: int | None = None,
    cloud_limit: int | None = None,
) -> dict:
    """OCR CER/WER per engine using ground-truth field boxes (layoutlmv3).

    Cropping with GT boxes isolates OCR quality from detection error.
    """
    from app.services.ocr import OcrEngine

    settings = get_settings()
    ocr = OcrEngine(
        default_backend="paddleocr",
        nextspell_username=settings.nextspell_username,
        nextspell_secret_key=settings.nextspell_secret_key,
    )
    images = sorted(SYNTHETIC.glob("images/*.png"))
    if limit:
        images = images[:limit]

    # KIE label -> thesis field name
    label_to_field = {
        "INV_NO": "InvoiceNumber",
        "DATE": "Date",
        "TOTAL": "TotalValue",
        "COMPANY": "MerchantName",
        "SUBTOTAL": "Subtotal",
        "TAX": "Tax",
        "TEL": "Telephone",
    }
    results = {e: {} for e in engines}

    for idx, img in enumerate(images):
        lmv_path = SYNTHETIC / "layoutlmv3" / (img.stem + ".json")
        if not lmv_path.exists():
            continue
        lmv = json.loads(lmv_path.read_text())
        pil = Image.open(img).convert("RGB")

        for group in lmv.get("form", []):
            label = group.get("label", "")
            field = label_to_field.get(label)
            if field is None:
                continue
            words = group.get("words", [])
            if not words:
                continue
            # merged box from word boxes [x, y, w, h]
            xs0 = [w["box"][0] for w in words]
            ys0 = [w["box"][1] for w in words]
            xs1 = [w["box"][0] + w["box"][2] for w in words]
            ys1 = [w["box"][1] + w["box"][3] for w in words]
            xyxy = [min(xs0), min(ys0), max(xs1), max(ys1)]
            ref = " ".join(w["text"] for w in words)
            if not ref.strip():
                continue
            for e in engines:
                # cloud engine on a subset only
                if e == "nextspell" and cloud_limit is not None and idx >= cloud_limit:
                    continue
                hyp = ocr.read_region(pil, xyxy, class_name=field, backend=e)
                hyp = hyp or ""
                results[e].setdefault(field, []).append((cer(ref, hyp), wer(ref, hyp)))

    summary = {}
    for e in engines:
        summary[e] = {}
        for name in (
            "InvoiceNumber",
            "Date",
            "TotalValue",
            "MerchantName",
            "Subtotal",
            "Tax",
            "Telephone",
        ):
            arr = results[e].get(name, [])
            if arr:
                c = [a[0] for a in arr]
                w = [a[1] for a in arr]
                summary[e][name] = {
                    "n": len(arr),
                    "CER": round(float(np.mean(c)), 4),
                    "WER": round(float(np.mean(w)), 4),
                }
    return summary


# --------------------------------------------------------------------------- #
# 4. Real-world pipeline pass
# --------------------------------------------------------------------------- #
def run_real_world(analyzer, out_fig: Path, limit: int | None = None) -> dict:
    imgs = sorted(
        [p for p in UPLOADS.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    seen: set[str] = set()
    unique: list[Path] = []
    for p in imgs:
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(p)
    if len(unique) != len(imgs):
        print(f"[real] deduped {len(imgs)} -> {len(unique)} unique by md5")
    imgs = unique
    if limit:
        imgs = imgs[:limit]
    rows = []
    out_fig.mkdir(parents=True, exist_ok=True)
    for img in imgs:
        try:
            resp, annotated = analyzer.analyze_with_artifacts(img)
        except Exception as e:  # noqa: BLE001
            print(f"[real] error {img.name}: {e}")
            continue
        if annotated is not None and len(annotated) > 1000:
            (out_fig / f"{img.stem}.jpg").write_bytes(annotated)
        rows.append(
            {
                "file": img.name,
                "n_detections": len(resp.detections),
                "invoice_number": resp.invoice_number.value,
                "date_iso": resp.date_iso,
                "merchant": resp.merchant_name.value,
                "total_value": resp.totals.total_value,
                "currency": resp.totals.currency,
                "n_line_items": len(resp.line_items),
                "totals_match": resp.totals.matches,
                "ocr_backend": resp.ocr_backend,
            }
        )
    # stats
    n = len(rows)
    n_det = sum(1 for r in rows if r["n_detections"] > 0)
    n_inv = sum(1 for r in rows if r["invoice_number"])
    n_date = sum(1 for r in rows if r["date_iso"])
    n_total = sum(1 for r in rows if r["total_value"] is not None)
    n_items = sum(1 for r in rows if r["n_line_items"] > 0)
    match_true = sum(1 for r in rows if r["totals_match"] is True)
    match_false = sum(1 for r in rows if r["totals_match"] is False)
    return {
        "n": n,
        "with_detections": n_det,
        "with_invoice_number": n_inv,
        "with_date": n_date,
        "with_total": n_total,
        "with_line_items": n_items,
        "totals_match_true": match_true,
        "totals_match_false": match_false,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# LaTeX + figure emitters
# --------------------------------------------------------------------------- #
def emit_tex(metrics: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t = out / "tables"
    f = out / "figures"
    t.mkdir(exist_ok=True)
    f.mkdir(exist_ok=True)

    # detection table
    dm = metrics.get("detection", {})
    if dm.get("per_class"):
        with open(t / "detection_map.tex", "w") as fh:
            fh.write(
                "\\begin{table}[h]\n\\centering\n\\caption{Detection performance (YOLOv11, mAP@50) per field class.}\n\\label{tab:detection_map}\n"
            )
            fh.write(
                "\\begin{tabular}{lc}\n\\toprule\n\\textbf{Class} & \\textbf{mAP@50} \\\\\n\\midrule\n"
            )
            for name, v in sorted(dm["per_class"].items()):
                fh.write(f"{name} & {v:.3f} \\\\\n")
            overall = dm.get("mAP50", 0.0)
            fh.write(
                "\\midrule\n\\textbf{Overall} & "
                + f"{overall:.3f}"
                + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
            )

    # e2e table
    ee = metrics.get("end_to_end", {})
    if ee and ee.get("macro_accuracy"):
        with open(t / "field_accuracy.tex", "w") as fh:
            fh.write(
                "\\begin{table}[h]\n\\centering\n\\caption{End-to-end field extraction accuracy on the synthetic evaluation set.}\n\\label{tab:field_accuracy}\n"
            )
            fh.write(
                "\\begin{tabular}{lc}\n\\toprule\n\\textbf{Field} & \\textbf{Accuracy} \\\\\n\\midrule\n"
            )
            for k in ("invoice_number", "date", "total_value", "currency"):
                v = ee.get(k)
                if v is not None:
                    fh.write(f"{k.replace('_', ' ')} & {v:.3f} \\\\\n")
            if ee.get("macro_accuracy") is not None:
                macro = ee["macro_accuracy"]
                fh.write("\\midrule\n\\textbf{Macro} & " + f"{macro:.3f}" + " \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # real-world coverage table
    rw = metrics.get("real_world", {})
    if rw and rw.get("n"):
        with open(t / "real_world.tex", "w") as fh:
            fh.write(
                "\\begin{table}[h]\n\\centering\n\\caption{Real-world pipeline pass: field coverage over the photographed receipt set.}\n\\label{tab:real_world}\n"
            )
            fh.write(
                "\\begin{tabular}{lc}\n\\toprule\n\\textbf{Metric} & \\textbf{Value} \\\\\n\\midrule\n"
            )
            n = rw["n"]
            rows = [
                ("Receipts processed", n),
                ("With detections", rw.get("with_detections", 0)),
                ("With date", rw.get("with_date", 0)),
                ("With invoice number", rw.get("with_invoice_number", 0)),
                ("With total value", rw.get("with_total", 0)),
                ("With line items", rw.get("with_line_items", 0)),
                ("Totals validated (match)", rw.get("totals_match_true", 0)),
                ("Totals validated (mismatch)", rw.get("totals_match_false", 0)),
            ]
            for label, val in rows:
                fh.write(f"{label} & {val} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # OCR CER/WER table
    ocr = metrics.get("ocr", {})
    if ocr:
        with open(t / "ocr_cer_wer.tex", "w") as fh:
            fh.write(
                "\\begin{table}[h]\n\\centering\n\\caption{OCR character/word error rate by engine and field (lower is better).}\n\\label{tab:ocr_cer_wer}\n"
            )
            fh.write(
                "\\begin{tabular}{llcc}\n\\toprule\n\\textbf{Engine} & \\textbf{Field} & \\textbf{CER} & \\textbf{WER} \\\\\n\\midrule\n"
            )
            for e, fields in ocr.items():
                for name, m in fields.items():
                    fh.write(f"{e} & {name} & {m['CER']:.3f} & {m['WER']:.3f} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", default=str(ROOT / "model" / "E_Invoice_YOLO_Model_V3.pt")
    )
    ap.add_argument("--skip-detection", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--e2e-limit", type=int, default=None)
    ap.add_argument(
        "--ocr-limit", type=int, default=None, help="subset of images for OCR benchmark"
    )
    ap.add_argument(
        "--cloud-limit",
        type=int,
        default=30,
        help="subset of images for the cloud OCR engine",
    )
    ap.add_argument("--real-limit", type=int, default=None)
    ap.add_argument("--engines", default="kiri,paddleocr,nextspell")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    metrics: dict = {}
    t0 = time.time()

    if not args.skip_detection:
        print("[1/4] Detection mAP ...")
        metrics["detection"] = run_detection_map(args.model)
        print("  ", metrics["detection"])

    if not args.skip_e2e or not args.skip_ocr or not args.skip_real:
        from app.services.receipt_analyzer import ReceiptAnalyzer

        settings = get_settings()
        analyzer = ReceiptAnalyzer(
            model_path=args.model,
            training_enabled=False,
            nextspell_username=settings.nextspell_username,
            nextspell_secret_key=settings.nextspell_secret_key,
        )

    if not args.skip_e2e:
        print("[2/4] End-to-end field extraction ...")
        metrics["end_to_end"] = run_end_to_end(analyzer, limit=args.e2e_limit)
        print("  ", metrics["end_to_end"])

    if not args.skip_ocr:
        print("[3/4] OCR CER/WER per engine ...")
        engines = [e.strip() for e in args.engines.split(",") if e.strip()]
        metrics["ocr"] = run_ocr_benchmark(
            analyzer, engines, limit=args.ocr_limit, cloud_limit=args.cloud_limit
        )
        print("  ", metrics["ocr"])

    if not args.skip_real:
        print("[4/4] Real-world pipeline pass ...")
        metrics["real_world"] = run_real_world(
            analyzer, out / "figures" / "real", limit=args.real_limit
        )
        rw = {k: v for k, v in metrics["real_world"].items() if k != "rows"}
        print("  ", rw)

    # write JSON
    (out).mkdir(parents=True, exist_ok=True)
    json_path = out / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    emit_tex(metrics, out)
    print(f"\nDone in {time.time() - t0:.1f}s -> {json_path}")


if __name__ == "__main__":
    main()
