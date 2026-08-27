# Research: Fast Khmer-English Receipt & Invoice Understanding

Companion to [`receipt_invoice_ocr_survey_report.md`](../receipt_invoice_ocr_survey_report.md)
(30 papers, 2021–2026). This document is the *decision layer*: what the
literature says, what we verified against primary sources, and which methods
this project actually implements — and why.

**Constraint that shapes every choice:** the *production* server has **1 GB
RAM and no GPU**. Heavy model training therefore happens on the user's
development laptop (**32 GB RAM + RTX 4060**) and only the small artifacts
(deployed models, rules, dictionaries) ship to the server. Anything that
needs a large transformer *at serving time* (LayoutLMv3, PaddleOCR-VL,
EasyOCR) is a Phase-3 academic option, not the default serving path —
but training them locally is now fully supported (`khmerdocai/training/`).

---

## 1. The four method families (survey §3)

| Family | Representative work | Strength | Cost | Khmer readiness |
|---|---|---|---|---|
| **Traditional OCR pipelines** (§3.1) | CRAFT + EasyOCR [1], Tesseract [8][27], YOLO+OCR [18][22] | Fast, established, cheap | Low (CPU OK) | **Tesseract only**, and even it needs fine-tuning for real receipts |
| **Layout-aware transformers** (§3.2) | LayoutLM/v2/v3 [1][8][30], LayoutXLM [3], Glean [23][24] | SOTA on SROIE/CORD/FUNSD | High (large models, fine-tuning data) | **None.** LayoutXLM's 11 pre-training languages exclude Khmer; LayoutLMv3 is English-centric |
| **Multimodal VLMs** (§3.3) | LLaVA [4], GPT-4V [14][31], Gemini [6] | Zero-shot, layout-native | Very high (API cost or big GPU); hallucination risk [4][33] | Unproven; KORIE [29] shows LLMs at ~25% F1 on noisy receipts |
| **Hybrid / rule systems** (§3.4) | OCRMiner [8], Glean stages [23][24] | Interpretable, fast, domain-tuned | Low | **Best fit** — rules + keywords are language-agnostic once you add a Khmer dictionary |

The survey's own conclusion (§7) is a hybrid: robust OCR + layout-aware
transformer + candidate generation + confidence-based review. We implement
the hybrid with **rule/keyword candidates instead of a transformer**, which
keeps the 1 GB RAM budget and gives the same Glean-style modularity
(OCR → candidates → scoring → assignment → validation).

---

## 2. Primary-source verification (we checked, not just cited)

The survey's §7.1 recommends **EasyOCR and PaddleOCR** for Khmer. We verified
this against the actual model inventories and it is **largely wrong** — an
important correction for your thesis:

| Claim (survey §7.1) | Verified reality | Evidence |
|---|---|---|
| "EasyOCR supports 80+ languages including Thai … fine-tune on Khmer" | EasyOCR's official model inventory has **no Khmer** (`easyocr/character/` lists ~100 languages, no `km_char.txt`; model hub has no Khmer model). Fine-tuning a *new* language is possible but DIY — no official path. | `github.com/JaidedAI/EasyOCR` `easyocr/character/` listing |
| "PaddleOCR supports multilingual … fine-tune on Khmer" | PaddleOCR's PP-OCRv3/v4/v5 multilingual configs cover arabic, cyrillic, devanagari, japanese, korean, latin, tamil, telugu, thai — **no Khmer config**. The unified 80-language dictionary (`ppocr_keys_v1.txt`) contains **0 Khmer codepoints** (U+1780–U+17FF). | `github.com/PaddlePaddle/PaddleOCR` `configs/rec/*/multi_language/`, `ppocr/utils/ppocr_keys_v1.txt` |
| "Tesseract 4.x/5.x has Khmer support, accuracy may be lower" | **True.** Official `tessdata` ships `khm.traineddata` and `script/Khmer.traineddata`. A 2025 study fine-tuning Tesseract on Khmer government fonts cut CER **0.88% → 0.35%** — i.e. default is usable, fine-tuning is a thesis-grade improvement. | `github.com/tesseract-ocr/tessdata`; ResearchGate "Enhancing Khmer OCR by Fine-Tuning Tesseract" (2025) |
| Kiri/NextSpell cloud OCR | **Khmer-native** commercial engine — this is why the project defaults to it. The survey never mentions it; it is the one OCR option that natively handles Khmer script today, at the cost of being a network API. | `nextocr-python` package in use |

**Implication:** the "fine-tune EasyOCR/PaddleOCR" advice is not actionable
without building Khmer training data first. The pragmatic fast stack is
**Kiri (cloud, default) + Tesseract khm+eng (local fallback)** — which is
exactly what `OCR_BACKEND=auto` implements.

---

## 3. Methods applied in this codebase (and where)

### 3.1 Preprocessing: deskew + denoise + contrast (`app/services/preprocess.py`, invoked by `app/pipeline/stages/rectification.py`)

- **Why:** survey §2.1 stage 1; KORIE [29] is the only benchmark that
  preserves real thermal-print artifacts (fading, banding, creases) and shows
  they dominate OCR error. Paper [35] is literally a receipt-rectification
  pipeline for smartphones. Cheap geometric fixes buy more accuracy than a
  better model.
- **What:** Perspective warp (4-point homography via OpenCV), Hough text-baseline
  deskew, upscale small images, autocontrast boost. PDF→PNG rasterization
  via pymupdf is available but not on the default serving path (image-only API).
- **Survey mapping:** [35] (rectification), [29] (noise), §7.4.1 step 1.

### 3.2 OCR: unified multi-backend (`app/services/ocr.py`)

- **hybrid** — smart routing: Khmer text fields (MerchantName, Item) → Kiri-OCR;
  numeric fields (Price, Quantity, Date, InvoiceNumber, TotalValue) → PaddleOCR.
- **kiri** — offline Khmer transformer OCR (kiri-ocr package).
- **paddleocr** — offline fine-tuned PP-OCRv5 model (SVTR + PPHGNetV2) with
  custom Khmer character dictionary for receipt text.
- **nextspell** — cloud OCR API for fallback.
- `ocr_default_backend` selects; `hybrid` is the default. The OCR output is
  backend-agnostic — each detection gets its text from the requested engine,
  and the pipeline never knows which engine produced it.
- **Survey mapping:** §7.1.3 hybrid OCR (script-aware routing implemented).

### 3.3 Extraction: Glean-style candidates + scoring (`app/pipeline/stages/field_picker.py`)

The survey's strongest architectural recommendation is Glean [23][24]:
**OCR → candidate generation → scoring → assignment**, with domain-knowledge
candidate generators (date formats, currency patterns, label lexicons). We
implement exactly that, with rules instead of ML scoring:

- **Bilingual label dictionary** — Khmer and English field labels
  (date/ថ្ងៃ, total/សរុប, tax/ពន្ធ, discount/បញ្ចុះតម្លៃ, cashier/អ្នកគិតលុយ,
  qty/ចំនួន, price/តម្លៃ, riel/រៀល/៛, dollar/ដុល្លារ/$ …) — survey §7.2.3.
- **Khmer digit normalization** — ០–៩ → 0–9 (U+17E0–17E9) so every amount,
  date and phone parser sees ASCII digits — survey §6.3.
- **Khmer calendar dates** — "ថ្ងៃទី 15 មករា 2026" → `2026-01-15` via a
  Khmer month table — survey §6.3.3 semantic alignment.
- **Candidate scoring** — label-matched confidence vs. standalone-regex
  fallback; Levenshtein fuzzy matching for OCR typos ("Tootal"→Total).
- **Evidence + needs_review** — every field records `evidence_text`,
  `evidence_region` (line index) and a review flag below a configurable
  confidence threshold — survey §5.3.6 / [33] human-in-the-loop.
- **New fields** — subtotal, tax, discount, cashier, line items: the survey's
  gap 5.2.3 ("insufficient attention to the full spectrum of fields").
- **Arithmetic validation** — total ≈ subtotal + tax − discount, else flag
  for review — survey §7.4.1 step 7.
- **Survey mapping:** [8] (rule+NER hybrid), [23][24] (Glean stages),
  [15] (Thai-English template generation — the closest bilingual analogue).

### 3.4 Layout: YOLO-based detection (`app/pipeline/stages/detection.py`)

Layout detection is integrated into the `DetectionAndOcrStage` pipeline stage.
The trained YOLOv11 V3 model (7 classes) detects regions directly from the
preprocessed image; each detection's crop is immediately OCR'd. This replaces
the earlier three-detector plan (mock / heuristic / yolo) with a single
unified detection+OCR pass.

For Phase 2 extension, DocLayout-YOLO (YOLOv10, ultralytics-compatible) is the
recommended pretrained starting point — real-time and trained on diverse
documents, drop-in via the existing detection stage.

### 3.5 Confidence & review loop

- `low_conf_threshold` flags low-confidence detections for active-learning collection.
- `TrainingCollector` (`app/services/training.py`) saves flagged receipts as training
  data (crops + manifest.jsonl) — the raw material for fine-tuning.
- Pipeline warnings and `totals.matches` flag signal receipts needing human review.

---

## 4. Khmer-specific findings the survey documents (§6.3) — status in this project

| Challenge (survey §6.3) | Status |
|---|---|
| Limited Khmer OCR | hybrid (Kiri + PaddleOCR) default; Kiri/PaddleOCR/NextSpell backends; Tesseract fine-tuning path documented (CER 0.88%→0.35% reported) |
| No Khmer NER / NLP tools | Bilingual keyword dictionary + rules instead of NER — works, explainable, no model needed |
| Code-switching (Khmer + English on one receipt) | Handled implicitly: both scripts matched by the same label dictionary; hybrid backend routes Khmer text → Kiri, Latin/numeric → PaddleOCR |
| Thermal printing artifacts | Preprocessing (denoise/CLAHE/deskew) mitigates; a thermal-augmentation dataset is Phase 2 |
| No Khmer dataset | `khmerdocai/` pipeline + KH-FUNSD [25] (first public Khmer layout dataset, Oct 2025) are the Phase-2 path |

---

## 5. What we deliberately did *not* do (and why)

- **No LayoutLMv3/LayoutXLM in the default path** — Khmer absent from
  LayoutXLM's languages; needs a labeled dataset and ~2 GB+ RAM. The
  complete fine-tuning pipeline (tokenizer extension for Khmer + training +
  inference) is scaffolded at `khmerdocai/training/layoutlmv3/` — run it the
  moment labeled data exists.
- **No EasyOCR local backend** — no official Khmer support
  (verified above); EasyOCR runtime is heavy on 1 GB RAM. PaddleOCR
  with custom Khmer character dictionary is now a supported backend.
- **No VLM (GPT-4V/LLaVA) extraction** — API cost, latency, and KORIE's
  ~25% F1 zero-shot finding [29] on noisy receipts; reserved for a
  human-review assistant, not the fast path.
- **No heavy ML-only layout** — YOLO layout detection is now the default
  serving path (unified with OCR in DetectionAndOcrStage).

---

## 6. Honest inventory: hardcoded vs. learned (defense-ready)

A frequent defense question is "did you hardcode everything?" — the honest
answer is *structured fields are rules (deliberately), line items are
rules-with-safety-nets, and the ML upgrade path is scaffolded and ready*.

| Component | Currently | Why | ML upgrade (ready) |
|---|---|---|---|
| Structured fields (total, date, invoice no., currency) | **Rules** (bilingual label dict + regex, Glean-style candidates) | Deterministic, explainable, zero data needed; formats are predictable | Fine-tuned LayoutLMv3 (scaffold ready) — expected to be *worse* here; that is the honest finding |
| Line items (open-vocabulary menu) | **Rules + raw-capture safety net** — qty×price regex → desc+amount → raw line with `needs_review` | Regex cannot know every menu item; the safety net guarantees nothing is silently dropped | **LayoutLMv3 token classification** (ITEM/QTY/PRICE) — the right tool; needs 50–100 labeled receipts |
| Spelling correction | **Dictionary** (km+en vocab + edit distance) | No published Khmer corrector exists; dictionary is the baseline contribution | Fine-tuned corrector / LM is future work |
| Layout regions | YOLO detection (integrated with OCR in DetectionAndOcrStage) | YOLOv11 V3 model trained on 7 receipt classes | DocLayout-YOLO (YOLOv10) weights as alternative starting point |
| OCR | Unified multi-backend: hybrid (Kiri+PaddleOCR), Kiri, PaddleOCR, NextSpell | Verified Khmer support (Tesseract no longer in default path) | Tesseract Khmer fine-tune (reported CER 0.88%→0.35%) |

**The research narrative this supports:** a fast, CPU-only, bilingual
Khmer-English receipt pipeline where *rules handle the predictable parts,
uncertainty is surfaced honestly (`needs_review`), and the learned-model
comparison (LayoutLMv3 vs. rules) is the thesis's experimental chapter.*
Nobody has published that comparison for Khmer receipts.

---

## 7. Key references used beyond the survey

- Cui et al., *PaddleOCR 3.0 Technical Report* (arXiv:2507.05595) — language coverage.
- *Enhancing Khmer OCR by Fine-Tuning Tesseract* (ResearchGate, 2025) — CER 0.88% → 0.35%.
- He et al., *DocLayout-YOLO* (arXiv:2410.12628) — real-time YOLOv10 layout, ultralytics-compatible.
- Thuon & Du, *KH-FUNSD* (APSIPA ASC 2025) — first Khmer layout dataset.
- Kasem et al., *KORIE* (Mathematics 2026) — thermal artifacts, PaddleOCR lowest CER 15.84% on Korean receipts.
