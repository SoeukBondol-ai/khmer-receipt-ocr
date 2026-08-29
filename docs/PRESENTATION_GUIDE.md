# KhmerDoc AI — Presentation Guide

This guide is designed for a 12–15 minute project or thesis presentation. It
separates what is implemented, what has been measured, and what remains future
work. Replace bracketed identity fields before presenting.

## One-sentence project explanation

> KhmerDoc AI is a FastAPI-based system that preprocesses photographs of Khmer
> receipts, uses a custom YOLOv11 model to locate seven important fields, applies
> field-aware Khmer OCR to each detected region, and returns validated structured
> JSON.

## Recommended slide deck

### Slide 1 — Title

**On the slide**

- **KhmerDoc AI: Information Extraction from Khmer Thermal Receipts**
- YOLOv11 + hybrid Khmer OCR + rule-based validation
- [Your name], [department], [university], [date]

**What to say**

> My project converts a photo of a Khmer receipt into structured information,
> including the merchant, invoice number, date, items, quantities, prices, and
> total. I combined object detection, OCR, spatial processing, and arithmetic
> validation in one API.

**Visual**: one original receipt beside an annotated receipt and a small JSON
result. A real annotated example is available in
`academic/thesis/figures/real/doc_561bcfa37d80.jpg`.

---

### Slide 2 — Problem and motivation

**On the slide**

- Khmer receipts contain mixed Khmer, English, digits, and currency symbols.
- Thermal paper can be faded, tilted, distorted, or low contrast.
- Receipt layouts differ between merchants.
- Khmer is a low-resource language with limited receipt datasets and OCR tools.
- Manual data entry is slow and error-prone.

**What to say**

> A general OCR system only gives text. My task is harder because the system must
> also understand which text is a date, which is a price, and which cells belong
> to the same item row. Khmer data and receipt-specific tools are limited, so the
> project also addresses a low-resource document-understanding problem.

---

### Slide 3 — Objectives and scope

**On the slide**

1. Detect seven receipt field classes.
2. Recognize Khmer and numeric text inside each detected region.
3. Reconstruct line-item rows.
4. Normalize dates, amounts, currencies, and Khmer digits.
5. Check whether the item sum matches the receipt total.
6. Expose the result through one FastAPI endpoint.

**Seven classes**: `Date`, `InvoiceNumber`, `Item`, `MerchantName`, `Price`,
`Quantity`, and `TotalValue`.

**Scope boundary**

> The current system accepts JPEG and PNG receipt images. It is not a general
> document parser and does not currently accept PDF uploads through the analysis
> endpoint.

---

### Slide 4 — My contribution

Use first-person wording to clearly answer “what did you do?”

**On the slide**

- I integrated and evaluated a custom seven-class YOLOv11 detector.
- I built a modular six-stage document pipeline.
- I implemented field-aware OCR routing between Kiri-OCR and fine-tuned
  PaddleOCR, with optional NextSpell cloud OCR.
- I implemented image rectification, line-item grouping, amount/date parsing,
  and totals validation.
- I built duplicate detection, active-learning data collection, artifact
  storage, a FastAPI endpoint, and automated tests.
- I built an evaluation harness that generates thesis metrics, tables, and
  figures.

**Important wording**

Say “I integrated and evaluated YOLOv11” unless you personally performed and
can explain every part of the original model training. Be precise about which
dataset preparation, annotation, training, fine-tuning, and backend work was
yours.

---

### Slide 5 — System architecture

**On the slide**

```text
JPEG/PNG upload
      ↓
Perspective correction + deskew + upscale + contrast
      ↓
YOLOv11: detect 7 field classes
      ↓
Crop each detected region + OCR retry
      ↓
Top-level field selection + spatial line-item grouping
      ↓
Date/amount normalization + totals validation
      ↓
Review flags + structured JSON + annotated image
```

**What to say**

> I chose a detection-first method. Instead of applying OCR to the whole page
> and guessing the meaning afterward, YOLO first identifies the semantic region.
> OCR then reads a smaller, targeted crop. This reduces irrelevant text and
> gives every OCR result a field label and position.

The six concrete pipeline stages are `RectificationStage`,
`DetectionAndOcrStage`, `FieldExtractorStage`, `SpatialTableStage`,
`TotalsValidationStage`, and `VlmFallbackStage`.

---

### Slide 6 — Image preprocessing method

**On the slide**

- Apply EXIF orientation and convert the image to RGB.
- Find a large four-sided document contour and apply a homography transform.
- If no contour is found, estimate text-line skew with a Hough transform.
- Trim excessive white borders.
- Upscale images whose longest edge is below 900 px, up to 3×.
- Apply automatic contrast when grayscale standard deviation is below 50.

**What to say**

> Preprocessing is conditional. A clean scan is mostly unchanged. A phone photo
> can be flattened, rotated, cropped, enlarged, or contrast-enhanced. Detection
> and OCR both use the same processed image, so their coordinates remain
> consistent.

**Visual**: show one “before” image and the processed image with the operations
written between them.

---

### Slide 7 — YOLOv11 detection method

**On the slide**

- Model: `E_Invoice_YOLO_Model_V3.pt`
- Dataset reported in the methodology: 907 receipt images
- Split: 837 train / 35 validation / 35 test
- Seven semantic classes
- Normal inference confidence threshold: 0.25
- If no boxes are found, retry once at 0.15
- Output per box: class, confidence, and `[x1, y1, x2, y2]`

**Method explanation**

YOLO is a one-stage object detector. It predicts bounding boxes and class
probabilities in one inference pass. During evaluation, a predicted box counts
as correct when its class is correct and its overlap with the ground-truth box
passes the required Intersection over Union (IoU) threshold.

Use this short definition in the defense:

> IoU is the intersection area divided by the union area of the predicted and
> ground-truth boxes. mAP summarizes precision and recall over confidence
> thresholds; mAP@50 uses IoU 0.5, while mAP@50:95 averages stricter IoUs from
> 0.5 to 0.95.

---

### Slide 8 — OCR method

**On the slide**

| Field type | Primary engine in hybrid mode | Reason |
|---|---|---|
| Merchant name, item | Kiri-OCR | Khmer/free-form text |
| Date, invoice no., quantity, price, total | fine-tuned PaddleOCR | structured and numeric text |
| Optional cloud comparison | NextSpell | Khmer-native cloud OCR |

For every YOLO box, the system:

1. adds 8 px of crop padding;
2. upscales a small crop by 3×;
3. runs the selected OCR engine;
4. retries an empty result using grayscale, autocontrast, and 2× enlargement;
5. falls back to another available local engine in hybrid mode.

**What to say**

> One OCR model was not best for every field. My hybrid design uses the semantic
> class already predicted by YOLO to choose the OCR engine. This is a practical
> example of combining complementary models.

**Accuracy note**: OCR crops are currently processed sequentially in the code.
Do not claim parallel OCR unless the implementation is changed and re-tested.

---

### Slide 9 — Field extraction and line-item reconstruction

**On the slide**

- Select top-level fields from the best detection of each class.
- Penalize date-like text when choosing an invoice number.
- Normalize common Khmer and international date formats to `YYYY-MM-DD`.
- Cluster `Item`, `Quantity`, and `Price` boxes by vertical alignment.
- Sort cells in reading order and merge/deduplicate item rows.
- Parse Khmer digits and receipt-specific amount formats.
- Compute `line_total = quantity × price`; missing quantity defaults to one.

**What to say**

> Detection gives independent boxes, but a useful receipt needs rows. I use box
> geometry—especially vertical midpoint and overlap—to decide which item,
> quantity, and price belong together. This is deterministic, explainable, and
> does not require another learned model.

---

### Slide 10 — Validation, uncertainty, and learning loop

**On the slide**

```text
sum_line_items = Σ(quantity × price)
matches = |receipt_total − sum_line_items| ≤ tolerance
```

- Default amount tolerance: 1.0
- Detect currency inconsistencies.
- Flag missing critical fields, low-confidence boxes, and total mismatches.
- Detect repeated uploads using a 64-bit perceptual dHash.
- Save uncertain samples for human review and later YOLO fine-tuning.
- Optionally store paired annotated images and result JSON in S3-compatible
  storage.

**Critical accuracy note**

The current `VlmFallbackStage` always records review reasons, but it calls a
real secondary VLM only when an external backend is explicitly configured.
Present it as an **uncertainty/review hook**, not as a completed VLM verification
system.

---

### Slide 11 — API and implementation

**On the slide**

- Python 3.12 and FastAPI
- `POST /api/v1/analyze`: one image in, complete structured result out
- `GET /api/v1/health`: service status
- Lazy loading for YOLO and OCR backends
- CPU-only PyTorch configuration
- Maximum upload: 15 MB
- Modular stages share a `PipelineContext`

**Example result**

```json
{
  "date_iso": "2022-11-06",
  "merchant_name": {"value": "...", "confidence": 0.74},
  "invoice_number": {"value": "...", "confidence": 0.86},
  "line_items": [{"name": "...", "quantity": "2", "price": "4000"}],
  "totals": {"total_value": 8000, "sum_line_items": 8000, "matches": true},
  "detections": []
}
```

---

### Slide 12 — Evaluation design

**On the slide**

Evaluate the stages separately because no single current dataset has both ideal
real-world coverage and complete field-value ground truth.

| Component | Data | Metric |
|---|---|---|
| YOLO detection | held-out receipt validation set | mAP@50, mAP@50:95, AP per class |
| OCR recognition | synthetic ground-truth field crops | CER and current OCR benchmark output |
| End-to-end synthetic | 30 synthetic receipts in current metrics | normalized field accuracy |
| Real-world pipeline | 6 photographed receipts in current metrics | field coverage, not accuracy |

**What to say**

> The datasets answer different questions. Ground-truth crops isolate OCR from
> detection error. Real photos test whether the full pipeline produces usable
> fields, but because they do not have verified transcriptions, I report
> coverage rather than claiming accuracy.

---

### Slide 13 — YOLO results

**On the slide**

- Overall mAP@50: **0.9126 (91.26%)**
- mAP@50:95: **0.5660 (56.60%)**

| Class | AP@50 |
|---|---:|
| TotalValue | 98.21% |
| Item | 97.66% |
| Price | 97.51% |
| InvoiceNumber | 96.15% |
| Quantity | 94.81% |
| Date | 80.58% |
| MerchantName | 73.87% |

**Interpretation**

> The detector is strong at locating compact, regularly positioned fields such
> as totals, items, and prices. Merchant names are hardest because their font,
> length, and position vary considerably. The drop from mAP@50 to mAP@50:95
> also shows that precise box localization can still improve.

Use `academic/thesis/figures/fig_detection_map.png` as the chart.

---

### Slide 14 — OCR and end-to-end results

**On the slide**

Selected CER values from the current generated metrics (lower is better):

| Field | Kiri | PaddleOCR | NextSpell |
|---|---:|---:|---:|
| Invoice number | 16.34% | 4.54% | **1.62%** |
| Date | 12.07% | 16.65% | **2.33%** |
| Total value | 15.55% | 4.96% | **1.36%** |
| Merchant name | 13.29% | 46.84% | **4.34%** |

Current real-world coverage over six evaluated images:

- detections: 5/6;
- line items: 4/6;
- invoice number: 1/6;
- date: 1/6;
- total: 1/6;
- valid matching total: 0/6.

The current synthetic end-to-end experiment reports **0% macro field
accuracy on 30 images**, largely because the real-trained detector does not
generalize to the clean synthetic layout domain.

**What to say**

> The most important result is the gap between detection performance on its
> held-out domain and full extraction on new domains. This means the project has
> a good detector baseline and a working system architecture, but not yet a
> production-ready end-to-end accuracy level.

---

### Slide 15 — Limitations

**On the slide**

1. Small real-world evaluation set and no verified field transcriptions.
2. Strong synthetic–real domain gap; current synthetic end-to-end accuracy is
   zero.
3. Merchant-name and free-form Khmer OCR are difficult.
4. Total extraction and arithmetic validation are unreliable on faded prints.
5. Layout classes do not include tax, subtotal, discount, telephone, or address.
6. Rule-based row grouping may fail on wrapped or multi-column item layouts.
7. OCR runs sequentially, which can increase latency on receipts with many boxes.
8. VLM verification is only an integration hook unless a backend is configured.
9. Cloud OCR needs credentials/network access and creates privacy, cost, and
   availability concerns.
10. No current latency, memory, precision/recall, or field-level F1 benchmark is
    reported for the complete real-world pipeline.

**What to say**

> I report these limitations because detector accuracy alone is not the same as
> end-to-end extraction accuracy. The largest scientific weakness is the lack of
> one consistently labeled real-world test set.

---

### Slide 16 — Next work

**On the slide**

**Priority 1 — trustworthy evaluation**

- Collect and de-duplicate at least 100–500 diverse real receipts.
- Manually transcribe every target field and create fixed train/validation/test
  splits.
- Report field precision, recall, F1, normalized accuracy, CER, latency, and
  failure rate with confidence intervals.
- Fix and rerun the WER implementation before presenting WER as a standard word
  metric.

**Priority 2 — model accuracy**

- Train YOLO jointly with real and domain-randomized synthetic images.
- Add blur, fading, creases, lighting, perspective, compression, and printer
  banding augmentation.
- Fine-tune OCR on real Khmer receipt crops, especially merchants and totals.
- Add hard-negative examples and more layout/template diversity.

**Priority 3 — extraction and production**

- Compare rule-based grouping with LayoutLMv3 or another layout-aware model.
- Implement asynchronous or batched OCR and measure latency.
- Configure and evaluate a real secondary VLM only for uncertain cases.
- Add privacy controls, monitoring, model versioning, and a review interface.

**Recommended thesis experiment**

> Compare three systems on the same labeled real test set: full-page OCR plus
> rules, YOLO plus hybrid OCR, and YOLO plus hybrid OCR plus validation. This
> ablation will show exactly which project component creates each improvement.

---

### Slide 17 — Conclusion

**On the slide**

- Built an end-to-end, modular Khmer receipt-analysis backend.
- YOLOv11 reached **91.26% mAP@50** on the detector evaluation set.
- Hybrid OCR exploits complementary Khmer-text and numeric recognizers.
- Spatial grouping and totals validation make the output structured and
  explainable.
- Real-world end-to-end reliability remains the main challenge.
- The next milestone is a larger, fully labeled real receipt benchmark.

**Closing statement**

> This project demonstrates that a detection-first pipeline is a promising and
> low-cost foundation for Khmer receipt digitization. Its main contribution is
> the complete modular workflow and a strong detection baseline. The next step
> is not to hide the failures, but to use labeled real data and active learning
> to turn that foundation into a reliable production system.

---

## Demonstration plan (2–3 minutes)

1. Start the API:

   ```bash
   UV_CACHE_DIR=/tmp/khmerdoc-uv-cache uv run uvicorn app.main:app --reload
   ```

2. Open `/docs` in the browser and choose `POST /api/v1/analyze`.
3. Upload one clear supported receipt image.
4. First show the annotated boxes.
5. Then show `date_iso`, top-level fields, `line_items`, and `totals.matches`.
6. Explain one warning or low-confidence result honestly.
7. Keep a screenshot and saved JSON as a backup in case model loading, OCR, or
   cloud connectivity is slow during the live presentation.

Avoid using a new unknown image for the only demo. Use one representative image
for the main demo and one difficult image to explain limitations.

## Likely defense questions and concise answers

### Why YOLO instead of only OCR?

> OCR recognizes characters but does not reliably assign semantic roles. YOLO
> locates and classifies the seven target regions first, so every OCR result has
> a field type and position.

### Why use more than one OCR engine?

> The benchmark shows complementary behavior: a recognizer that works well on
> numeric fields may perform poorly on free-form Khmer text. Hybrid routing uses
> the YOLO class to select the more suitable engine.

### What is the difference between mAP and OCR accuracy?

> mAP measures whether the system found and localized the correct field box. CER
> measures errors in the text read inside a box. A box can be detected correctly
> while its text is recognized incorrectly.

### Why can mAP be high while end-to-end accuracy is low?

> They were measured on different domains, and end-to-end success requires every
> stage to work: preprocessing, detection, OCR, parsing, and normalization. Errors
> accumulate through the pipeline.

### Why is MerchantName the weakest detection class?

> Merchant names vary in typography, length, language, and page position more
> than prices or totals, so their visual pattern is less consistent.

### Is the system using a VLM now?

> The implemented stage detects uncertainty and provides a configurable hook.
> Without an explicitly configured backend, it only flags the receipt for review.

### Is the system production-ready?

> No. The architecture and detector baseline are working, but the current
> real-world evaluation is too small and field coverage is too low. A labeled,
> diverse real-world benchmark and further training are required.

### What is the most important next step?

> Create one fully transcribed real-world dataset and use it for both training
> and a fixed held-out end-to-end evaluation. That resolves the largest evidence
> gap and directs the next model improvements.

## Claims to use and claims to avoid

**Safe claims based on the current repository**

- The backend implements a six-stage YOLO + OCR receipt pipeline.
- The detector metric file reports mAP@50 0.9126 and mAP@50:95 0.5660.
- Three OCR backends are implemented, with field-aware local hybrid routing.
- The current generated real-world table contains six images and reports
  coverage, not ground-truth accuracy.
- Active-learning sample collection, perceptual-hash deduplication, and optional
  S3-compatible artifact storage are implemented.

**Do not claim without new evidence**

- “The full system is 91% accurate.” The 91.26% number is detector mAP@50.
- “OCR is parallel.” The current implementation loops through crops
  sequentially.
- “A VLM automatically corrects errors.” The default stage only records flags.
- “The system was evaluated accurately on 23 or 26 real receipts.” The current
  generated metrics/table contain six evaluated images and no field ground truth.
- “End-to-end accuracy is high.” The current synthetic end-to-end result is zero.
- “The service is verified to fit in 1 GB RAM.” This is a design target, not a
  measured result in the current metrics.

## Repository inconsistencies to fix before final submission

1. `academic/thesis/Chapter/7_results.tex` still says NextSpell produced no
   usable output, but `academic/thesis/metrics.json` and the generated OCR table
   report that NextSpell has the lowest CER.
2. The results chapter says 23 real receipts were evaluated; the current metrics
   and generated table say six. The methodology and conclusion also mention 26
   collected images. Distinguish “collected,” “valid images,” and “actually
   evaluated,” or regenerate all files from one fixed corpus.
3. The results prose contains PaddleOCR CER values that differ from the generated
   table. Use `academic/thesis/metrics.json` as the current source of truth until
   the benchmark is rerun.
4. The current `wer()` function removes whitespace before splitting into words,
   so values such as 3.700 are not standard WER. Fix it and regenerate the table,
   or omit WER from the presentation and show CER only.
5. Documentation that says OCR is parallel should be updated unless concurrency
   is implemented.
6. Describe the VLM fallback as a flag/hook unless a real backend is configured
   and evaluated.

## Final preparation checklist

- Use no more than 5–6 short points per visible slide; keep detailed explanations
  in speaker notes.
- Put the pipeline diagram, one detection example, the mAP chart, and one failure
  example in the main deck.
- Define IoU, mAP, and CER once; do not overload the audience with equations.
- Label every result with its dataset size and metric.
- Separate detection, OCR, and end-to-end results.
- Rehearse a 12-minute version and reserve 3 minutes for the demo.
- Prepare offline screenshots and JSON.
- Never hide a failed field; explain the likely stage and the planned fix.
