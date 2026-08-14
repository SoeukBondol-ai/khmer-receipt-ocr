# KhmerDoc AI — Backend

FastAPI backend for Khmer receipt & invoice analysis. One endpoint does
everything: upload a receipt image → the trained YOLOv11 model detects the
six receipt fields → each detected region is OCR'd (NextSpell cloud, with a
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

No hardcoded regex extraction — the model already knows the six fields:

| class_id | class_name |
|----------|------------|
| 0 | `InvoiceNumber` |
| 1 | `Item` |
| 2 | `LineItem` |
| 3 | `Price` |
| 4 | `Quantity` |
| 5 | `TotalValue` |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/analyze` | Analyze a receipt/invoice image (JPEG/PNG) in one call |
| `GET`  | `/api/v1/health`  | Health check |

`POST /api/v1/analyze` accepts a multipart file upload (`file`). It returns:

- `invoice_number` — best `InvoiceNumber` detection + OCR text
- `total_value` — best `TotalValue` detection + OCR text
- `line_items` — `Item`/`LineItem`/`Price`/`Quantity` grouped into rows
- `detections` — the raw list of every detection (class, bbox, confidence, OCR text)
- `ocr_backend` — `"nextspell"`, `"tesseract"`, or `"none"`

## How it works

```
Upload (JPEG/PNG)
  → YOLOv11 detect the 6 receipt fields
  → crop each box (with padding + upscale for small text)
  → OCR each crop (parallel)
  → group Item/LineItem/Price/Quantity into line-item rows
  → structured JSON
```

Post-processing is intentionally defensive: date/time stamps are not reported
as `invoice_number`, and `Price` values that don't look like money are dropped.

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
| `YOLO_MODEL_PATH` | `model/best.pt` | Trained YOLOv11 weights |
| `YOLO_CONFIDENCE_THRESHOLD` | `0.25` | Detection confidence cutoff |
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
    api/deps.py                  # cached ReceiptAnalyzer dependency
    api/router.py                # /api/v1 router
    api/v1/routes/analyze.py     # POST /api/v1/analyze
    api/v1/routes/health.py      # GET /api/v1/health
    core/config.py               # pydantic-settings (.env)
    core/exceptions.py           # HTTP error helpers
    core/lifespan.py             # app startup
    schemas/receipt.py           # response schemas
    services/receipt_analyzer.py # YOLO → crop → OCR → group
  scripts/
    predict_receipt.py           # simple class+bbox prediction demo
  model/best.pt                  # trained YOLOv11 weights
  tests/                         # pytest suite
```

## Simple prediction script

```bash
uv run python scripts/predict_receipt.py \
  --image receipt.jpg \
  --model model/best.pt \
  --conf 0.25
```

Loads the model, runs a prediction, and prints the class name + bounding box
for each detection.
