# KhmerDoc AI — Thesis

English-only LaTeX thesis for the project **"Khmer Thermal Receipt Layout
Detection and Information Extraction Using Computer Vision and OCR"**.

Built to mirror the ITC engineering-project template (the senior's
`Report/` sample), compiled with **tectonic** (XeTeX-based, no system LaTeX
install needed).

## What's here

```
thesis/
  main.tex                     # preamble + document assembly
  cover.tex, cover2.tex        # title + approval pages (ITC logos)
  Chapter/
    1_acknowledgment.tex
    2_abstract.tex
    3_abbreviation.tex
    4_introduction.tex         # Ch. I
    5_literature_review.tex    # Ch. II  (from the 30-paper survey)
    6_methodology.tex          # Ch. III (grounded in app/ code)
    7_results.tex              # Ch. IV  (real metrics + figures)
    8_conclusions.tex          # Ch. V
    9_references.tex           # thebibliography (IEEE-ish)
    10_appendices.tex
  figures/                     # generated PNGs + annotated real receipts
  tables/                      # generated LaTeX tables (from metrics.json)
  img/                         # ITC logos
  metrics.json                 # raw evaluation numbers
```

## Build

```bash
cd academic/thesis
tectonic main.tex          # or: ~/.local/bin/tectonic main.tex
# -> main.pdf
```

## Re-run the evaluation

```bash
cd backend
uv run python scripts/eval_thesis.py \
    --model model/E_Invoice_YOLO_Model_V3.pt \
    --engines kiri,paddleocr,nextspell \
    --cloud-limit 30
uv run python scripts/make_thesis_figures.py
```

Results are written to `academic/thesis/metrics.json`, LaTeX tables to
`academic/thesis/tables/*.tex`, figures to `academic/thesis/figures/`.

## What is DONE (auto-drafted)

- Full LaTeX skeleton + ITC title/approval pages (compiles to 36+ pages).
- **Chapter I (Introduction)** — background, problem, objectives, scope,
  significance, timeline, structure (from `PROJECT_DESCRIPTION.txt`).
- **Chapter II (Literature Review)** — organized from the 30-paper survey
  (`receipt_invoice_ocr_survey_report.md`) + research gap.
- **Chapter III (Methodology)** — grounded in the actual code: synthetic data
  generation, preprocessing, YOLOv11 (7 classes), OCR backends (Kiri /
  fine-tuned PaddleOCR / NextSpell), field + line-item extraction, totals
  validation, evaluation metrics.
- **Chapter IV (Results)** — real numbers:
  - Detection mAP@50 = **0.913** (mAP@50:95 = 0.566), per-class AP in
    `tables/detection_map.tex` + `figures/fig_detection_map.png`.
  - OCR CER/WER per engine in `tables/ocr_cer_wer.tex` + `fig_ocr_cer.png`.
  - Real-receipt coverage in `tables/real_world.tex` + annotated receipts in
    `figures/real/`.
- **Chapter V (Conclusions)** — findings, contributions, limitations, future work.
- **References** — the bibliography database.
- **Appendices** — classes, pipeline, Khmer dict, project layout, API example,
  eval commands.

## What YOU must fill in (marked `% TODO` / placeholders)

In `main.tex` (identity block) and the chapters:

- `\studentname`, `\supervisor`, `\departmenthead`,
  `\companysupervisor`, `\defensedate`, `\schoolyear` — your real details.
- `Chapter/1_acknowledgment.tex` — personalize (co-supervisor, family, friends).
- `Chapter/9_references.tex` — the `survey` entry is a self-citation
  placeholder; replace or split into the specific papers you actually cite.
  The `KhmerOCRFinetune` ResearchGate entry needs a verified full citation.
- `Chapter/2_abstract.tex` — insert the final headline numbers.

## Honest caveats (also stated in the thesis)

- **Detection mAP** is measured on the real Roboflow thermal-receipt dataset
  (`storage/roboflow_dataset`), which is the correct in-domain set.
- **OCR CER/WER** are measured on *ground-truth* field boxes of the synthetic
  set, isolating OCR quality from detection error.
- **End-to-end field accuracy on synthetic images is ~0**: the YOLO detector
  (trained on real thermal photos) does not generalize to the clean
  computer-rendered synthetic images. Real receipts lack field-value ground
  truth, so end-to-end behavior is reported as a coverage analysis. This
  synthetic↔real domain gap is discussed as a limitation + future work.
- Draft prose is a strong starting point; a defense-ready thesis still needs
  your voice, exact numbers in context, and any department formatting tweaks.
