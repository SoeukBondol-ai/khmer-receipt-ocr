# Roadmap: from fast heuristic pipeline to thesis-grade system

Three phases. **Phase 1 is implemented and tested** (this branch). Phases 2–3
are the academic arc — each one maps to a survey finding and produces a
citable contribution.

---

## Phase 1 — Fast heuristic pipeline ✅ (done)

What exists now, verified by `pytest` and a live API smoke test:

- [x] Deskew + enhance preprocessing (survey §2.1, [29], [35])
- [x] Pluggable OCR: Kiri cloud (Khmer-native) / Tesseract `khm+eng` local
- [x] **OCR comparison harness** (`scripts/ocr_benchmark.py`) — CER/WER +
      field-match per engine, single image or corpus mode, JSON output for
      the thesis appendix (professor requirement)
- [x] **Bilingual post-OCR spelling correction** (km+en receipt vocabulary,
      edit-distance + known-misspelling table, case-preserving, evidence
      recorded) — see `docs/THESIS.md §2`
- [x] Heuristic layout detection from OCR line boxes (RLSA-style [27])
- [x] Glean-style bilingual extraction ([23][24]) with Khmer digits, Khmer
      calendar dates, evidence, `needs_review`, arithmetic validation
- [x] New fields: subtotal, tax, discount, cashier, line items (gap 5.2.3)
- [x] Human-in-the-loop correction endpoint fixed + exposed (schema bug,
      snapshot bug, missing route) (§5.3.6)
- [x] Test suite: `backend/tests/` (32 tests) — extraction, preprocessing,
      layout, spelling correction, benchmark metrics

**Try it:**

```bash
cd backend && uv sync
sudo pacman -S tesseract tesseract-data-khm   # local OCR (optional)
cp .env.sample .env                            # fill NEXTSPELL_* or set OCR_BACKEND=tesseract
uv run uvicorn app.main:app --reload
# POST /api/v1/documents/upload → /ocr → /extract → /layout
```

---

## Phase 2 — Dataset + learned layout (the "ML" phase)

Goal: replace the heuristic with a *trained* model, using the dataset
machinery already scaffolded in `khmerdocai/`.

1. **Collect & annotate** (survey §7.3, KH-FUNSD [25] hierarchy):
   - `khmerdocai/scripts/data_collection/` already crawls Khmer gov docs;
     extend to receipts/invoices (500–1000 docs, survey §7.3.1).
   - **Synthetic receipts first** (survey §7.3.3, [15][36]): the generator at
     `khmerdocai/training/data_synthesis/generate_receipts.py` renders
     Khmer+English receipts with pixel-perfect ground truth (images + text +
     FUNSD-style word boxes + fields JSON) and thermal-style degradation.
     It already produced `datasets/synthetic_receipts_v1/` (40 receipts,
     verified end-to-end: Kiri OCR reads the digits correctly, all fields
     match). Use it to bootstrap LayoutLMv3 fine-tuning before any manual
     labeling.
   - Annotate YOLO layout boxes (guide: `khmerdocai/docs/annotation-guide-yolo-layout.md`)
     and/or FUNSD-style entities (fields + key→value links).
2. **Train layout YOLO** (`khmerdocai/training/yolo/`):
   - `uv add ultralytics`; start from **DocLayout-YOLO** weights (YOLOv10,
     arXiv:2410.12628 — real-time, diverse documents) instead of yolov8n.
   - Evaluate mAP50 vs. the heuristic detector on a held-out set — this
     comparison is a publishable table ("heuristic vs. YOLO on Khmer docs").
3. **OCR fine-tune (optional but high-value):**
   - Fine-tune Tesseract on Khmer fonts → reported CER 0.88%→0.35%
     (ResearchGate 2025). This is the cheapest Khmer OCR win available.
   - PaddleOCR custom Khmer rec model is possible but needs a char dictionary
     + dataset — bigger effort (see Phase 3).
4. **Thermal-noise augmentation** (survey §7.3.4, KORIE [29]):
   - simulate fading, banding, creases → train/robustness-test pipeline.

**Exit criteria:** layout detector with mAP50 ≥ 0.8 on Khmer receipts;
field-level F1 report per field (date, total, tax, …).

---

## Phase 3 — Khmer layout-aware extraction (thesis contribution)

This is where the survey's "research gap" (§5.2.1 — only ONE paper on Khmer
business documents [25]) becomes your contribution.

1. **LayoutLMv3 / LayoutXLM fine-tune** (survey §7.2): **RUNNING — PROVEN ✅**
   - The scaffold at `khmerdocai/training/layoutlmv3/` has been **executed
     end-to-end on the RTX 4060 laptop** with synthetic data (2026-08-11):
     20 epochs / 71 s, train_loss 0.0557, eval_loss 0.1066; held-out
     predictions were perfect on DOC_TYPE/INV_NO/DATE/TEL/ITEM/QTY/PRICE/
     AMOUNT/SUBTOTAL/TAX/TOTAL/THANK (COMPANY missed — needs more data).
   - Known gaps to close for the thesis: (a) more synthetic diversity
     (hundreds of receipts, more merchants/items), (b) real receipt
     fine-tuning once labeled data exists, (c) seqeval F1 reporting
     (currently loss-based), (d) COMPANY class needs more examples.
   - Compare against the Phase-1 rule pipeline: expect the transformer to win
     on open-vocabulary items (line items), lose on structured fields
     (total/date); the hybrid answer is *rules for easy fields + model for
     hard fields*.
2. **Multimodal / VLM evaluation** (survey §3.3, [4][31]):
   - zero-shot GPT-4V/LLaVA on the same test set — KORIE [29] predicts
     poor price-field performance on noisy receipts; your numbers are the
     evidence.
3. **Cross-lingual transfer from Thai** (survey §7.2.2, [15]):
   - Thai-English receipt data → fine-tune → Khmer; measure transfer gain.
4. **Synthetic data generation** (survey §7.3.3, [15][36]):
   - template-based receipt renderer (Khmer + English, domain randomization)
     to bootstrap datasets without manual collection.

**Evaluation harness** (survey §7.5): field-level P/R/F1, CER/WER for OCR,
ANLS for end-to-end, processing-time per doc. All three pipeline variants
(rule / heuristic-layout / fine-tuned) share one benchmark script so the
comparison tables in your thesis are reproducible.

---

## Ideas with academic value (pick 1–2)

- **Khmer thermal-receipt benchmark** — there is no public one; KORIE [29]
  is Korean-only, KH-FUNSD [25] is forms not thermal receipts. A small
  public Khmer thermal-receipt dataset + baseline numbers would be a genuine
  contribution.
- **Heuristic-vs-YOLO layout ablation** on Khmer documents.
- **Rule-vs-LayoutLMv3 extraction ablation** with error analysis by field.
- **Tesseract Khmer fine-tune reproduction** (CER 0.88%→0.35%) on your own
  receipt corpus.
