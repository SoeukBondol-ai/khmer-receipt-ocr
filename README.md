# KhmerDoc AI — Backend

FastAPI backend for Khmer receipt & invoice analysis. One endpoint does
everything: upload a receipt image → the trained YOLOv11 model detects the
four receipt fields → each detected region is OCR'd (NextSpell cloud, with a
Tesseract fallback) → a structured JSON result comes back.

## Quick start

```bash
cd backend
uv sync
cp .env.sample .env          # add your NEXTSPELL_* credentials
uv run uvicorn app.main:app --reload
```

Then:

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "file=@receipt.jpg"
```

```json
{
  "invoice_number": {"value": "RC190320/054", "confidence": 0.48, "bbox": [401, 345, 545, 374]},
  "total_value":    {"value": "KHR 96.000",   "confidence": 0.52, "bbox": [767, 908, 1054, 959]},
  "line_items": [
    {"name": "1 I - Tea With Milk", "quantity": null, "price": "1.95", "confidence": 0.75}
  ],
  "detections": [
    {"class_name": "Item", "class_id": 1, "confidence": 0.75, "bbox": [49, 472, 192, 503], "text": "1 I - Tea With Milk"}
  ],
  "image_width": 594,
  "image_height": 1026,
  "ocr_available": true,
  "ocr_backend": "nextspell"
}
```

The V4 detector focuses on four fields needed for item extraction
(`model/best_v4.pt`):

| class_id | class_name |
|----------|------------|
| 0 | `Item` |
| 1 | `Price` |
| 2 | `Quantity` |
| 3 | `TotalValue` |

## Detection results

| Model | Fields | Evaluated on | mAP@50 | mAP@50:95 |
|-------|--------|--------------|--------|-----------|
| YOLOv11-Nano, 4 classes (thesis benchmark) | `Item`, `Price`, `Quantity`, `TotalValue` | 35 held-out test receipts | **0.994** | 0.686 |
| YOLOv11, 7 classes (earlier) | the four above, plus `Date`, `InvoiceNumber`, `MerchantName` | 35 held-out validation receipts | 0.913 | 0.566 |

- The two rows are not directly comparable: they cover different fields and
  different data splits. The older thesis files in `academic/thesis/` report the
  7-class result.
- The 4-class result comes from the thesis benchmark (558 training receipts,
  1280x1280 input), using the Khmer Thermal Receipts dataset from Roboflow
  Universe.
- These scores measure layout detection only, not OCR or end-to-end extraction.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/analyze` | Analyze a receipt/invoice image (JPEG/PNG) in one call |
| `GET`  | `/api/v1/health`  | Health check |

`POST /api/v1/analyze` accepts a multipart file upload (`file`). It returns:

- `total_value` — best `TotalValue` detection + OCR text
- `line_items` — `Item`/`Price`/`Quantity` grouped into rows
- `totals` — normalized `total_value` + the integrity cross-check (see below)
- `receipt_id` — UUID linking the annotated image and result JSON
- `image_hash` — 64-bit perceptual hash (dHash) of the receipt image
- `duplicate_of` — `receipt_id` of an identical receipt seen before, else `null`
- `artifacts` — bucket keys/URLs of the paired artifacts when storage is on
- `detections` — the raw list of every detection (class, bbox, confidence, OCR text)
- `ocr_backend` — `"hybrid"`, `"kiri"`, `"paddleocr"`, `"nextspell"`,
  `"easyocr"`, `"darayut"`, or `"none"`. EasyOCR is English/numeric-only because its
  official pretrained language set does not include Khmer.
  Darayut is an experimental Khmer recognizer loaded from a pinned revision of
  `Darayut/khmer-text-recognition` and receives the text crops detected by YOLO.

## Preprocessing before inference

Photos of receipts are often tilted and low-contrast. Before YOLO runs, the
image is deskewed (Hough text-baseline detection), upscaled when small, and
contrast-boosted when washed out (`app/services/preprocess.py`). All OCR
crops come from the same processed image, so boxes stay consistent. Straight,
high-contrast scans pass through nearly unchanged (disable with
`PREPROCESS_ENABLED=false`).

## Receipt deduplication

Every upload gets a 64-bit perceptual dHash (robust to resize/compression).
The hash is looked up in a small JSON index (`storage/detections/hash_index.json`,
thread-safe, gitignored); a match within `HASH_THRESHOLD` bits returns the
original `receipt_id` in `duplicate_of`, so the platform can reject or reuse
the earlier result instead of re-processing — and re-encoded copies of the
same receipt are still caught.

## Active learning (training data collection)

Every analysis that the model gets *wrong or unsure* about is automatically
saved as future training data under `storage/training/` (gitignored):

```
<receipt_id>.jpg                    full receipt, for context
crops/<receipt_id>_<Class>_<n>.jpg  each flagged detection's crop
manifest.jsonl                      append-only index (one line per sample)
```

Flags that trigger collection: `no_detections` (model found nothing),
`low_conf` (confidence below `LOW_CONF_THRESHOLD`, default 0.6),
`ocr_empty` (OCR couldn't read a crop), and `total_mismatch` (Σ line totals
≠ total_value). Each manifest line records the class, confidence, bbox, OCR
text, and the `receipt_id` that links back to the annotated image + JSON in
the bucket. For *flagged* receipts, **every** detection is saved (not just
the errors) so the exported label files are complete — an unlabeled box
would otherwise teach the model to ignore it. To train V4: review the crops
(``scripts/review_labels.py``), export to a YOLO dataset
(``scripts/export_training_data.py``), and fine-tune
(``scripts/finetune.py``). Collection is thread-safe and never fails a
request.

## The training loop (label → fine-tune → deploy)

Three scripts close the human-in-the-loop cycle. Nothing else is needed —
the collector (above) feeds them automatically:

```bash
# 1. Review the flagged crops: keep / change class / delete / exclude receipt
python scripts/review_labels.py --show
#    writes storage/training/corrections.jsonl

# 2. Export reviewed data to a YOLO dataset (images + labels + receipts.yaml)
python scripts/export_training_data.py
#    writes storage/training/dataset/

# 3. Fine-tune from the current weights (transfer learning) → V4
python scripts/finetune.py --epochs 50 --imgsz 1280
#    writes model/E_Invoice_YOLO_Model_V4.pt
```

Deploy by pointing `YOLO_MODEL_PATH` at the new weights, then the loop
restarts: production flags → review → fine-tune → V5. Because training
continues from the existing weights, the model keeps its 7-class knowledge
and only learns what the new labels disagree with. The backend ships
CPU-only PyTorch, so expect slower training than on a GPU — fine for
dozens of receipts.

## Bucket storage (auto-upload)

Set `BUCKET_NAME` (and optionally `BUCKET_REGION`, `BUCKET_ENDPOINT_URL`,
`BUCKET_PREFIX`) in `.env` and add `boto3` (`uv add boto3`) to enable it.
Every successful analysis then uploads two paired artifacts under one folder:

```
<prefix>/<receipt_id>/annotated.jpg   bounding boxes drawn on the image
<prefix>/<receipt_id>/result.json     this same response, incl. artifacts keys
```

The response's `artifacts` block exposes the object keys/URLs, so the image
and its JSON always "attach" to each other. Works with any S3-compatible
store (AWS S3, GCS via HMAC keys, MinIO, R2). Storage failures never fail
the request — they are reported in `artifacts.error` instead.

## OCR reliability (automatic retry)

NextSpell is a cloud OCR and occasionally drops or mangles a crop. When the
first pass returns nothing, the analyzer retries once with grayscale +
autocontrast + 2× upscale and a different page-segmentation mode (`--psm 4`
for Tesseract), rescuing many low-contrast thermal crops.

## Integrity validation (`totals`)

Thermal-receipt OCR is noisy, so the API never trusts raw numbers blindly.
Every `line_item` carries a normalized `line_total` (`quantity × price`) and a
`currency`; the `totals` block then answers *"does this receipt add up?"*:

```json
{
  "currency": "KHR",
  "total_value_raw": "8,000-22 KHR",
  "total_value": 8000.22,
  "sum_line_items": 7995.22,
  "matches": false,
  "tolerance": 1.0,
  "warnings": ["Σ line totals (7995.22) ≠ total_value (8000.22) (diff -5.00)"]
}
```

`matches` is `true`/`false` when both sides are computable, `null` when either
is missing/unparseable (with a `warnings` explanation). The amount parser
(`app/services/amounts.py`) handles all common receipt conventions:
`4,500` (comma thousands), `96.000` (Khmer period thousands), `1.95`
(decimal), `7,995-22` (dash decimal on thermal printers), and currencies
`KHR`/`Riel`/`៛`/`$`/`USD`/`Rp` as prefix or suffix.

## How it works

```
Upload (JPEG/PNG)
  → YOLOv11 detect the 7 receipt fields
  → crop each box (with padding + upscale for small text)
  → OCR each crop (parallel, with a contrast-enhancing retry)
  → group Item/Price/Quantity into line-item rows + normalize amounts
  → validate Σ(qty × price) against total_value
  → upload annotated image + result JSON to the bucket (if configured)
```

Post-processing is intentionally defensive: date/time stamps are not reported
as `invoice_number`, and `Price` values that don't look like money are dropped.
Amounts are normalized and cross-checked against the total (see the
`totals` section above).

## OCR backend

Chosen automatically:

- **NextSpell (Kiri cloud)** when `NEXTSPELL_USERNAME` + `NEXTSPELL_SECRET_KEY`
  are set in `.env` — the Khmer-accuracy default.
- **Tesseract** otherwise (needs the binary + `khm`/`eng` data).

Install Tesseract either way:

```bash
# system-wide (needs sudo)
sudo pacman -S tesseract tesseract-data-khm        # Arch
sudo apt install tesseract-ocr tesseract-ocr-khm   # Debian/Ubuntu
```

```bash
# no sudo — already done on this machine:
# Tesseract + leptonica + khm/eng data under ~/.local/opt/tesseract,
# with a wrapper at ~/.local/opt/tesseract/bin/tesseract that sets
# LD_LIBRARY_PATH + TESSDATA_PREFIX automatically.
```

Then point `TESSERACT_CMD` at it in `.env`.

## Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `YOLO_MODEL_PATH` | `model/best_v4.pt` | V4 YOLOv11 weights (4 classes) |
| `YOLO_CONFIDENCE_THRESHOLD` | `0.25` | Detection confidence cutoff |
| `BUCKET_NAME` | — | S3-compatible bucket (enables auto-upload) |
| `BUCKET_REGION` | — | e.g. `ap-southeast-1` (omit for GCS/MinIO/R2 endpoints) |
| `BUCKET_ENDPOINT_URL` | — | e.g. `https://storage.googleapis.com` for GCS/MinIO/R2 |
| `BUCKET_PREFIX` | `e-invoice` | Folder prefix for uploaded artifacts |
| `PREPROCESS_ENABLED` | `true` | Deskew/upscale/contrast before YOLO |
| `HASH_INDEX_PATH` | `storage/detections/hash_index.json` | Seen-receipt hash index |
| `HASH_THRESHOLD` | `8` | Max dHash distance still "same receipt" |
| `TRAINING_DIR` | `storage/training` | Where unsure predictions are collected |
| `TRAINING_ENABLED` | `true` | Toggle active-learning collection |
| `LOW_CONF_THRESHOLD` | `0.6` | Confidence below this → flagged as `low_conf` |
| `NEXTSPELL_USERNAME` | — | Kiri cloud OCR (enables NextSpell) |
| `NEXTSPELL_SECRET_KEY` | — | Kiri cloud OCR |
| `TESSERACT_LANG` | `khm+eng` | Fallback OCR languages |
| `TESSERACT_CMD` | `tesseract` | Fallback OCR binary |
| `MAX_UPLOAD_MB` | `15` | Upload size limit |
| `CORS_ORIGINS` | `http://localhost:3000,...` | Allowed CORS origins |

## Tests

```bash
uv run pytest tests/ -q
```

## Project structure

```
backend/
  app/
    main.py                      # FastAPI app
    api/deps.py                  # cached ReceiptAnalyzer + BucketStorage deps
    api/router.py                # /api/v1 router
    api/v1/routes/analyze.py     # POST /api/v1/analyze
    api/v1/routes/health.py      # GET /api/v1/health
    core/config.py               # pydantic-settings (.env)
    core/exceptions.py           # HTTP error helpers
    core/lifespan.py             # app startup
    schemas/receipt.py           # response schemas
    services/
      receipt_analyzer.py        # pipeline orchestration: detect → OCR → structure
      ocr.py                     # OcrEngine: NextSpell/Tesseract + retry pass
      preprocess.py              # deskew / upscale / contrast before inference
      perceptual.py              # dHash + HashRegistry (deduplication)
      training.py                # active-learning collector (crops + manifest)
      amounts.py                 # money parsing + totals validation
      dates.py                   # date parsing/normalization (ISO)
      labels.py                  # canonical V4 4-class mapping
      imaging.py                 # image helpers (jpeg_bytes, blank_image)
      storage.py                 # S3-compatible artifact upload
  scripts/
    detect_receipt.py            # CLI: detect → annotated image + JSON → upload
    predict_receipt.py           # simple class+bbox prediction demo
    review_labels.py             # interactive labeling of flagged crops
    export_training_data.py      # reviewed data → YOLO dataset
    finetune.py                  # continue training from the V4 weights
  model/best_v4.pt               # trained YOLOv11 V4 weights (4 classes)
  tests/                         # pytest suite
```

Each service module has one responsibility, so it can be tested and improved
independently: OCR backends live in `ocr.py`, money in `amounts.py`, dates in
`dates.py`, and the analyzer just orchestrates them.

## Simple prediction script

```bash
uv run python scripts/predict_receipt.py \
  --image receipt.jpg \
  --model model/best_v4.pt \
  --conf 0.25
```

Loads the model, runs a prediction, and prints the class name + bounding box
for each detection.
