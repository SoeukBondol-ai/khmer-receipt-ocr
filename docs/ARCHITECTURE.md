# Architecture: The Fast Khmer-Doc Pipeline

```
                          ┌─────────────────────────────────────────────┐
                          │ POST /api/v1/documents/{id}/ocr            │
                          └──────────────────┬──────────────────────────┘
                                             ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 1. PREPROCESS  (preprocessing_service.py · OpenCV + pymupdf · ~ms)     │
│    PDF → PNG (200 dpi) · deskew (minAreaRect) · median+CLAHE ·         │
│    optional Otsu binarize  →  storage/preprocessed/{id}.png            │
└──────────────────────────────────────────────────────────────────────────┘
                                             ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 2. OCR  (OCR_BACKEND=auto|kiri|tesseract)                               │
│    Kiri/NextSpell cloud  ── Khmer-native, needs API keys                │
│    Tesseract khm+eng     ── local, bbox lines, zero cost                │
│    output: {text, lines:[{text, confidence, bbox?}]}                    │
│    → storage/ocr_outputs/{id}.json                                      │
└──────────────────────────────────────────────────────────────────────────┘
                                             ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 3. LAYOUT  (layout_detector_type=mock|heuristic|yolo)                    │
│    heuristic: cluster OCR line bboxes by whitespace gaps →               │
│    header / table / total_section / form_field / footer                  │
│    yolo: ultralytics model (Phase 2)                                     │
│    → storage/layouts/{id}.json                                           │
└──────────────────────────────────────────────────────────────────────────┘
                                             ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 4. EXTRACTION  (extraction_service.py — Glean-style candidates)          │
│    bilingual label dictionary (ថ្ងៃ=date, សរុប=total, ពន្ធ=tax …)         │
│    Khmer digit normalization (០-៩→0-9) · Khmer calendar dates            │
│    label→value pairing (inline / next-line) · fuzzy OCR-typo matching    │
│    evidence_text/region + needs_review (confidence threshold)            │
│    arithmetic validation (total = subtotal + tax − discount)             │
│    → storage/extractions/{id}.json                                       │
└──────────────────────────────────────────────────────────────────────────┘
```

## Module map

| Module | Responsibility |
|---|---|
| `app/services/preprocessing_service.py` | deskew/enhance/rasterize, caches per-document PNG |
| `app/services/nextspell_service.py` | Kiri cloud OCR backend (`source="nextspell"`) |
| `app/services/tesseract_service.py` | local Tesseract backend (`source="tesseract"`), bbox lines |
| `app/services/ocr_pipeline.py` | orchestrates preprocess → OCR, error envelope, caching |
| `app/services/layout_service.py` | `MockLayoutDetector` · `HeuristicLayoutDetector` · `YOLOLayoutDetector` |
| `app/services/extraction_service.py` | candidate generation + scoring for all fields |
| `app/services/extraction_pipeline.py` | reads OCR JSON → extraction JSON |
| `app/services/correction_service.py` | human-in-the-loop corrections (fixes the evidence-schema bug) |
| `app/api/deps.py` | backend factory (`get_ocr_service`), detector selection |
| `app/schemas/` | Pydantic contracts incl. `PreprocessingInfo`, evidence fields, `LineItem` |

## Key design decisions

1. **Backend-agnostic OCR contract.** Both OCR services return
   `{"text", "raw_response": {"lines": [{text, confidence, bbox?}]}}`.
   The extraction stage never knows (or cares) which engine produced the
   text. Swap engines by env var only.

2. **Caching at every stage.** OCR / layout / extraction JSON are keyed by
   `document_id`; `force=true` re-runs. Preprocessed PNGs are reused.

3. **Everything runs in `asyncio.to_thread`.** CPU/IO work (OpenCV,
   Tesseract, Kiri HTTP) never blocks the event loop — single worker OK.

4. **Failure is an envelope, not a crash.** OCR errors become
   `{"text": "OCR Failed: …"}` — the API stays up, the UI shows the error.

5. **1 GB RAM budget.** No torch, no transformers in the default path.
   `ultralytics`/`paddleocr` are opt-in extras for Phase 2/3 experiments.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `OCR_BACKEND` | `auto` | `kiri` / `tesseract` / `auto` (Kiri if credentials else Tesseract) |
| `TESSERACT_LANG` | `khm+eng` | languages passed to Tesseract |
| `PREPROCESSING_ENABLED` | `true` | deskew+enhance before OCR |
| `DESKEW_ENABLED` | `true` | geometric skew correction |
| `BINARIZE_ENABLED` | `false` | Otsu binarization (opt-in) |
| `PDF_DPI` | `200` | PDF→PNG resolution |
| `LAYOUT_DETECTOR_TYPE` | `mock` | `mock` / `heuristic` / `yolo` |
| `REVIEW_CONFIDENCE_THRESHOLD` | `0.7` | fields below this get `needs_review=true` |

## Tesseract local setup (one-time)

```bash
# Arch
sudo pacman -S tesseract tesseract-data-khm
# Debian/Ubuntu
sudo apt install tesseract-ocr tesseract-ocr-khm
# then
cd backend && uv sync
```
