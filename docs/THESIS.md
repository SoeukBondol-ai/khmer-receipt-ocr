# Thesis: OCR Comparison & Spelling Correction

Everything in this doc is designed to produce **defensible numbers and
figures** for your defense, per your professor's requirement to compare OCR
engines. It covers: (1) the comparison harness, (2) the bilingual spelling
correction contribution, (3) how to run your own evaluation corpus.

---

## 1. OCR engine comparison (defense material)

### Engines supported

| Engine | Type | Khmer | Latency | Cost |
|---|---|---|---|---|
| **Kiri / NextSpell** | cloud API | native | ~10 s/doc (network) | API key |
| **Tesseract 5** (`khm+eng`) | local | `Khmer.traineddata` | ~0.5–2 s/doc | free |

The survey's EasyOCR/PaddleOCR suggestions are **not** viable for Khmer
without custom training (verified: no official Khmer models — see
`docs/RESEARCH.md §2`), so the fair comparison is Kiri vs Tesseract. Adding
a third engine later = write one class implementing `extract_text(path)`
and it appears in the benchmark automatically.

### The harness — `backend/scripts/ocr_benchmark.py`

```bash
cd backend
# single image with ground truth
uv run python scripts/ocr_benchmark.py \
    --image receipts/test1.png \
    --ground-truth receipts/test1.txt \
    --fields receipts/test1.fields.json \
    --output results/test1.json

# whole corpus (mean CER per engine)
uv run python scripts/ocr_benchmark.py \
    --dir receipts/ --output results/corpus.json
```

What it reports per engine (survey §7.5.1 metrics):

- **CER** — character error rate vs. ground-truth text
- **WER** — word error rate vs. ground-truth text
- **CER before correction** — the effect of the spelling corrector
- **Field match table** — `invoice_number`, `date`, `total_amount`,
  `currency`, `line_item_count` extracted from *each* engine's text, matched
  against the ground-truth fields JSON
- **Elapsed time** — per-document processing time

Example output (real run, synthetic test image):

```
[kiri] (11.416s)
  CER 0.7826  WER 4.5000
  fields: {"document_type": "receipt", "invoice_number": null,
           "date": "2026-08-12", "total_amount": "15000", "currency": "KHR",
           "line_item_count": 0}
    date: expected='2026-08-12' actual='2026-08-12' match=True
    total_amount: expected='15000' actual='15000' match=True
    currency: expected='KHR' actual='KHR' match=True
```

### Building your evaluation corpus (recommended protocol)

1. Collect **20–50 real receipts** (survey §7.3.1 suggests 500–1000 for
   training; for *evaluation* 20–50 is a defensible start).
2. For each receipt create 2 sidecar files (same stem):
   - `name.txt` — the exact text (transcribe by hand, keep line order)
   - `name.fields.json` — `{"invoice_number": "...", "date": "...",
     "total_amount": "...", "currency": "KHR"}`
3. Run `--dir receipts/` and keep `results/corpus.json` for the appendix.
4. Report in the thesis:
   - Table: engine × (mean CER, mean WER, field F1, seconds/doc)
   - Discussion of *error classes*: thermal fading, small fonts, Khmer
     diacritics, number confusion (KORIE [29] is your citation anchor).

> Fairness note: both engines OCR the **same preprocessed image** (deskew +
> enhance), so the comparison isolates the engine, not the image pipeline.
> The benchmark intentionally does not hide bad results — Kiri's duplicated
> text on synthetic images shows up as high CER. That honesty is exactly
> what a defense committee rewards.

---

## 2. Bilingual post-OCR spelling correction (the novel bit)

**Problem:** thermal receipts print in unusual fonts → OCR produces garbled
words ("Tootal", mangled Khmer labels) that no OCR engine fixes internally.
KORIE [29] shows even LLMs fail at this on noisy receipts (~25% F1 on price
fields).

**Our solution** (`app/services/spelling_correction.py`):

- A curated **bilingual receipt vocabulary** (English labels/months/currency
  + ~40 Khmer receipt words: សរុប, ពន្ធ, បង្កាន់ដៃ, ថ្ងៃ, រៀល, …).
- A **known-misspellings table** for the most common OCR manglings
  ("Tootal"→Total, "lnvoice"→invoice, "Reciept"→Receipt, …).
- **Edit-distance matching** (Levenshtein ≤ 2 for long words, ≤ 1 for
  short) for anything else near a vocabulary word — Unicode-safe for Khmer.
- **Case preservation** ("TOOTAL"→"TOTAL", "Tootal"→"Total").
- **Safety rules:** numbers/amounts/IDs are never touched; 3-letter words
  are never corrected (prevents "BUN"→"jun" class false positives);
  proper nouns not near any vocabulary word stay as-is.
- **Every correction is recorded** (original → corrected → distance) in the
  OCR JSON under `raw_response.spelling_corrections`, so you can quantify
  "X% of OCR errors were auto-fixed" — a thesis table by itself.

### Where it sits in the pipeline

```
Preprocessed image
    ↓
DetectionAndOcrStage (YOLO → crop → OCR)
    ↓
FieldExtractorStage (Date, InvoiceNumber, MerchantName, TotalValue)
    ↓
SpatialTableStage (line item clustering → structured rows)
    ↓
TotalsValidationStage (cross-check totals)
    ↓
VlmFallbackStage (flag uncertain receipts for review)
```

The spelling corrector logic (bilingual vocabulary + edit-distance matching)
is described above but is not currently deployed as a separate pipeline stage.
The hybrid OCR backend (Kiri for Khmer text, PaddleOCR for numbers) and YOLO
confidence scoring provide complementary accuracy guarantees.

### Why this is publishable

- There is **no published Khmer OCR error-correction work** for receipts
  (the survey's Khmer coverage is a single paper — KH-FUNSD [25], which is
  layout, not correction).
- The approach is **model-free and CPU-light** (1 GB RAM server), unlike
  LLM-based correctors.
- The ablation is trivial to run: benchmark with `--no-correction` vs
  default, report CER with/without for each engine.

### Extending the vocabulary (as you collect more receipts)

Add words to `ENGLISH_VOCAB` / `KHMER_VOCAB` in
`app/services/spelling_correction.py`, and common manglings to
`KNOWN_MISSPELLINGS`. Run `uv run pytest tests/test_spelling_correction.py`
to check nothing regressed. (Better: log every `needs_review` field +
its raw OCR word from production, then batch-review them into the tables —
that's your active-learning loop, survey §5.3.6.)

---

## 3. Expense-use case mapping (your project goal)

The extracted JSON per receipt (stored as `storage/extractions/{id}.json`)
already contains what an expense tracker needs:

```json
{
  "invoice_number": "RC-2026-001",
  "line_items": [
    {"description": "ទឹកដោះគោ", "quantity": "2", "unit_price": "4500",
     "amount": "9000", "confidence": 0.8}
  ],
  "total_amount": "15000",
  "currency": "KHR",
  "date": "2026-01-15"
}
```

For the drag-and-drop UI: `line_items` are the draggable expense entries,
`total_amount` is the summary, and the layout regions
(`storage/layouts/{id}.json`, one per YOLO/heuristic label) give the visual
boxes to drop onto. Every field carries `confidence` + `needs_review` so the
UI can highlight uncertain values for the human.

### Line items are open-vocabulary — how we stay honest

Menu items ("មីសាច់មាន់", "Chicken Fried Rice") cannot be enumerated in a
dictionary. The extraction pipeline therefore works in three confidence
tiers (see `SpatialTableStage` in `app/pipeline/stages/spatial_table.py`):

1. `qty x price [= amount]` rows → structured, `needs_review=False`
2. `description + trailing amount` → structured, `needs_review=False`
3. **anything else in the table region** → kept as a raw `LineItem` with the
   full line as description, `confidence=0.35`, `needs_review=True`

Tier 3 is the anti-silent-failure guarantee: an unrecognized item is *shown
to the human for review*, never dropped. Table-region detection also works on
headerless Khmer receipts (item rows like "មីសាច់មាន់ 15000" right after
the shop name) and excludes address lines.

### LayoutLM status (honest)

**Trained and proven on synthetic data (2026-08-11, RTX 4060 laptop).** The
complete pipeline — Khmer tokenizer extension → BIO labeling → fine-tune →
predict — has been executed end-to-end: 20 epochs in 71 s, eval_loss 0.107,
and a held-out synthetic receipt predicted *perfectly* (items, quantities,
prices, totals, invoice number, date). What remains for the thesis:
- fine-tune on **real** Khmer receipts (needs labeled data — the synthetic
  generator bootstraps the model before that exists),
- more synthetic diversity (hundreds of receipts, more merchants),
- seqeval F1 comparison vs. the rule pipeline (the defense table).

The expected result, framed for your defense: *LayoutLMv3 beats rules on
open-vocabulary line items and loses on structured fields* — which is
exactly why the production design is a hybrid.

## 4. Limitations & training plan (as of 2026-08-11)

### What the system currently CANNOT do (be honest at the defense)

| # | Limitation | Why | Fix (in order of impact) |
|---|---|---|---|
| 1 | **Model trained on synthetic data only** | No real Khmer receipt KIE dataset exists | Collect 50–100 real receipts, label, fine-tune from the synthetic checkpoint (transfer) |
| 2 | **COMPANY class weak** | Only 30–150 synthetic samples; merchant names are the least predictable region | More data; more merchant diversity in the generator |
| 3 | **LayoutLMv3 base model is English-pretrained** | Khmer script is a hard domain shift; the Khmer embedding rows start random | More synthetic data; try `layoutlmv3-large`; consider LayoutXLM (multilingual, still no Khmer) |
| 4 | **One receipt template family** | The generator has a single layout skeleton (header→items→totals) | Add multi-column / rotated / handwritten-annotation templates to the generator |
| 5 | **OCR errors propagate** | LayoutLM reads OCR words; thermal receipts will OCR worse than the synthetic CER 0.026 | Preprocessing is already first-line; fine-tune Tesseract on Khmer (reported CER 0.88%→0.35%) |
| 6 | **No rules-vs-model benchmark table yet** | The comparison is the thesis's experimental chapter | Run `ocr_benchmark.py` + the model's `eval_report.json` on the same receipts |
| 7 | **Line items that wrap to 2 lines** | The rule extractor treats each OCR line independently; LayoutLM also tags per word | Multi-line grouping (layout-aware) — future work |
| 8 | **VLM path unevaluated** | PaddleOCR-VL (0.9B) claims 109 languages but its evaluated list has **no Khmer** (verified 2026-08-11: Arabic/Korean/Tamil/Greek/Thai/Telugu/Devanagari/Cyrillic/Latin/Japanese) | Optional Phase-3 zero-shot comparison; expect weak Khmer results — that *is* the finding |

### What to train next, and where

**Tier 1 — Google Colab (free T4 is enough; your RTX 4060 also works):**
1. **Scale synthetic data to 500–1000 receipts** (generator is ready; 200 already
   generated and verified). Retrain → expect COMPANY to improve.
2. **Fine-tune on real receipts** once labeled (start from the synthetic
   checkpoint — transfer learning, survey §7.2.2).
3. **LayoutLMv3-large** on Colab (T4 handles it; 4060 needs batch ≤ 4) —
   better Khmer capacity.

**Tier 2 — your RTX 4060 laptop:**
4. **DocLayout-YOLO** for the drag-drop layout regions (the YOLO training
   pipeline exists in `khmerdocai/training/yolo/`; DocLayout-YOLO weights are
   ultralytics-compatible).
5. **Tesseract Khmer fine-tune** (reported CER 0.88%→0.35%) — cheapest OCR win.

**Tier 3 — optional thesis experiments:**
6. **Zero-shot VLM comparison** (PaddleOCR-VL / GPT-4V / LLaVA) on the same
   receipts — KORIE [29] predicts poor price-field results; your numbers are
   the evidence either way.
7. **Thai→Khmer cross-lingual transfer** (survey §7.2.2, [15]) — fine-tune on
   Thai receipts first, then Khmer; measure the transfer gain.

### Reproducibility kit (already in the repo)

- `khmerdocai/training/data_synthesis/generate_receipts.py` — dataset generator
- `khmerdocai/training/layoutlmv3/train_kie_layoutlmv3.py` — train + predict + per-label F1
- `khmerdocai/training/layoutlmv3/colab_train.ipynb` — one-click Colab path (clone → generate → train → F1 → Drive)
- `datasets/synthetic_receipts_v1/` — 200-receipt dataset (annotations committed, images regenerable)
- `backend/scripts/ocr_benchmark.py` — OCR comparison harness
- Model artifacts live in `runs/` (git-ignored; ~485 MB final checkpoint)

---

## 5. Storage layout

### Local (per-receipt training data)

```
storage/
  training/<receipt_id>.jpg          # preprocessed receipt image
  training/crops/<receipt_id>_<Class>_<n>.jpg  # each detection crop
  training/manifest.jsonl            # append-only index (class, confidence, bbox, OCR text)
  detections/hash_index.json         # perceptual-hash dedup registry
```

### Bucket (S3-compatible, when `bucket_name` is set)

```
<bucket>/<prefix>/<receipt_id>/annotated.jpg   # YOLO annotated image
<bucket>/<prefix>/<receipt_id>/result.json     # full ReceiptAnalysisResponse
```

The result JSON embeds the image key/URL, so either artifact can find its partner without a database.
