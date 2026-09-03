# Architecture: Modular Document Pipeline

```
POST /api/v1/analyze
         │
         ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 1. RECTIFICATION  (app/pipeline/stages/rectification.py)                   │
│    Loads image, runs perspective warp + deskew + upscale + contrast        │
│    via app/services/preprocess.py.  Sets context.processed_image.          │
└──────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 2. DETECTION + OCR  (app/pipeline/stages/detection.py)                     │
│    YOLOv11 V3 model (7 classes) on processed image → bounding boxes.       │
│    Crops each box, runs OCR via app/services/ocr.py                        │
│    (hybrid | kiri | paddleocr | nextspell | easyocr) → text.              │
│    Sets context.detections + context.annotated_image.                       │
└──────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 3. FIELD EXTRACTOR  (app/pipeline/stages/field_picker.py)                  │
│    Picks Date, InvoiceNumber, MerchantName, TotalValue from detections.     │
│    Normalizes dates to ISO 8601 via app/services/dates.py.                  │
│    Sets context.date, context.invoice_number, context.merchant_name,         │
│    context.total_value, context.date_iso.                                   │
└──────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 4. SPATIAL TABLE  (app/pipeline/stages/spatial_table.py)                    │
│    Clusters Item/Price/Quantity detections into 2D rows via vertical        │
│    mid-line overlap projection. Merges multi-line items, deduplicates,       │
│    computes line_total = qty × price with currency.                          │
│    Sets  context.line_items.                                                │
└──────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 5. TOTALS VALIDATION  (app/pipeline/stages/totals_validation.py)            │
│    Cross-checks Σ(line totals) against TotalValue via app/services/amounts.py│
│    Detects currency mismatches.                                              │
│    Sets context.totals (matches, tolerance, warnings).                       │
└──────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 6. VLM FALLBACK  (app/pipeline/stages/vlm_fallback.py)                      │
│    Flags receipts for secondary verification when: total mismatches,        │
│    low-confidence detections, missing critical fields (TotalValue, Date,     │
│    InvoiceNumber). Records flags in context.metadata + context.warnings.      │
└──────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
   ReceiptAnalysisResponse + annotated JPEG
```

## Orchestration

`app/pipeline/orchestrator.py` → `DocumentPipelineOrchestrator` runs all 6 stages
sequentially against a `PipelineContext` (defined in `app/pipeline/base.py`), which
holds mutable state passed down the chain.

`app/services/receipt_analyzer.py` → `ReceiptAnalyzer` wires the orchestrator with a
lazily-loaded YOLO model + `OcrEngine`, exposes `analyze()` and
`analyze_with_artifacts()` for the API.

## Module map

| Module | Responsibility |
|---|---|
| `app/pipeline/base.py` | `PipelineContext` (shared mutable state) + `PipelineStage` (ABC) |
| `app/pipeline/orchestrator.py` | `DocumentPipelineOrchestrator` — runs stages sequentially |
| `app/pipeline/stages/rectification.py` | `RectificationStage` — load image, deskew/perspective warp |
| `app/pipeline/stages/detection.py` | `DetectionAndOcrStage` — YOLO detection → crop → OCR per box |
| `app/pipeline/stages/field_picker.py` | `FieldExtractorStage` — pick date/invoice/merchant/total from detections |
| `app/pipeline/stages/spatial_table.py` | `SpatialTableStage` — 2D row clustering → ReceiptLineItems |
| `app/pipeline/stages/totals_validation.py` | `TotalsValidationStage` — cross-check Σ(line totals) vs TotalValue |
| `app/pipeline/stages/vlm_fallback.py` | `VlmFallbackStage` — flag uncertain receipts for secondary verification |
| `app/services/receipt_analyzer.py` | `ReceiptAnalyzer` — entry point that wires pipeline + lazy YOLO + OCR |
| `app/services/ocr.py` | `OcrEngine` — hybrid/Kiri/PaddleOCR/NextSpell/EasyOCR |
| `app/services/labels.py` | YOLO class definitions (7 classes) + line-item class set |
| `app/services/amounts.py` | `parse_amount`, `looks_like_amount`, `parse_quantity`, `validate_totals` |
| `app/services/dates.py` | `date_iso`, `is_date_like` — Khmer date parsing + ISO normalization |
| `app/services/preprocess.py` | `preprocess` — deskew, perspective warp, upscale, contrast boost |
| `app/services/perceptual.py` | `dhash` + `HashRegistry` — perceptual hash deduplication |
| `app/services/training.py` | `TrainingCollector` — active-learning: save low-confidence detections as training data |
| `app/services/storage.py` | `BucketStorage` — S3-compatible upload of annotated JPEG + result JSON |
| `app/services/imaging.py` | `jpeg_bytes`, `blank_image` — shared image helpers |
| `app/api/deps.py` | DI cache for `ReceiptAnalyzer`, `HashRegistry`, `BucketStorage` |
| `app/schemas/receipt.py` | Pydantic models for all receipt schemas |

## Key design decisions

1. **Modular pipeline pattern.** Each stage is a `PipelineStage` subclass with a
   single `process(context) → context` method. Stages are composable, testable in
   isolation, and can be reordered or replaced.

2. **Hybrid OCR routing.** `OcrEngine._run_hybrid()` routes Khmer text fields
   (MerchantName, Item) → Kiri-OCR and numeric fields (Price, Quantity, Date,
   InvoiceNumber, TotalValue) → PaddleOCR for speed. Falls back through available
   backends when a backend returns nothing.

3. **Single request, single call.** `POST /api/v1/analyze` returns the complete
   structured result in one response. No multi-step flow.

4. **Lazy model loading.** YOLO model + all OCR backends are lazily initialized on
   first use so server startup stays fast. `deps.py` caches with `@lru_cache`.

5. **Failure is an envelope, not a crash.** Missing OCR backends return
   `ocr_available=False` instead of 500 errors. Storage upload failures never fail
   the request.

6. **Deduplication via perceptual hashing.** Identical receipts re-uploaded return
   `duplicate_of` pointing to the original `receipt_id`. Hash index in
   `storage/detections/hash_index.json`.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `yolo_model_path` | `model/best_v4.pt` | V4 weights: Item, Price, Quantity, TotalValue |
| `yolo_confidence_threshold` | `0.25` | minimum YOLO detection confidence |
| `ocr_default_backend` | `hybrid` | `hybrid` / `kiri` / `paddleocr` / `nextspell` / `easyocr` |
| `paddle_model_dir` | `model/paddleocr/inference` | PaddleOCR inference config + weights directory |
| `paddle_dict_path` | `model/paddleocr/dict_khmer.txt` | PaddleOCR character dictionary |
| `nextspell_username` | `""` | NextSpell cloud OCR API username |
| `nextspell_secret_key` | `""` | NextSpell cloud OCR API secret |
| `preprocess_enabled` | `true` | deskew + perspective warp + contrast before detection |
| `hash_index_path` | `storage/detections/hash_index.json` | perceptual hash dedup index |
| `hash_threshold` | `8` | max Hamming distance (of 64 bits) for "same receipt" |
| `training_dir` | `storage/training` | active-learning output directory |
| `training_enabled` | `true` | collect low-confidence detections as training data |
| `low_conf_threshold` | `0.6` | confidence below which a detection is flagged for training |
| `bucket_name` | `""` | S3 bucket name (empty disables bucket storage) |
| `bucket_region` | `""` | S3 region |
| `bucket_endpoint_url` | `""` | S3 endpoint (set for GCS/MinIO/R2) |
| `bucket_prefix` | `e-invoice` | object key prefix in the bucket |
| `max_upload_mb` | `15` | max upload size in megabytes |
| `cors_origins` | `http://localhost:3000,...` | comma-separated allowed origins |
| `api_v1_prefix` | `/api/v1` | API version prefix |
| `app_name` | `KhmerDocAI` | FastAPI title |
| `app_env` | `local` | deployed environment label |

## Active-Learning (TrainingCollector)

`app/services/training.py` implements `TrainingCollector`, which saves evidence for
low-confidence / failed receipts under `storage/training/`. When flagged, saves:

- `<receipt_id>.jpg` — the (preprocessed) receipt image
- `crops/<receipt_id>_<Class>_<n>.jpg` — each detection's crop
- `manifest.jsonl` — append-only index with class, confidence, bbox, OCR text

Companion scripts: `scripts/review_labels.py`, `scripts/export_training_data.py`,
`scripts/finetune.py`.

## Bucket Storage

`app/services/storage.py` implements `BucketStorage`, an S3-compatible uploader
(AWS S3, GCS via HMAC, MinIO, Cloudflare R2). Constructed with empty
`bucket_name=""` to disable. When enabled, each `receipt_id` pairs an annotated
JPEG and result JSON:

    <prefix>/<receipt_id>/annotated.jpg
    <prefix>/<receipt_id>/result.json

The JSON embeds the image key/URL, so either artifact can find its partner.
