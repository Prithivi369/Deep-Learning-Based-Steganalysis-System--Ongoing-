# Steganography Detection Platform — Execution Plan

> **Scope:** 10-hour build. EfficientNet only for training. No Hamming detection.
> **Goal:** Working web platform + cross-tool benchmark results.

---

## Decisions (Fixed — Do Not Revisit)

| Decision | Choice |
|---|---|
| Models to train | EfficientNet V2-S only |
| Hamming | Encoder available in web demo (encode only). No detector. No training. |
| lsb_grayscale | Excluded — not RGB |
| stego_b64 / stego_zip in test set | Collapse into LSBTest (treat as LSB) |
| Web framework | Flask |
| Normalization | Add ImageNet normalize to dataset.py before first training run |

---

## Phase 0 — Bug Fixes (30 min) ← START HERE

### 0.1 Fix `model/config.py` — ResNet crash
Remove `ModelTypes.ResNet` from the assertion in `get_config()` and from the `--model-type` help string.
Also add `--down-sample-size-train` and `--down-sample-size-test` args.

### 0.2 Fix `model/dataset.py` — ImageNet normalization
After `v2.ToDtype(torch.float32, scale=True)` add:
```python
v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```
Note: `scale=True` converts [0,255] → [0,1] first, which is required before Normalize.

---

## Phase 1 — Environment + Data (1.5 hours)

### 1.1 Write `requirements.txt` at repo root
```
torch torchvision Pillow opencv-python scikit-learn tqdm matplotlib flask imageio
```

### 1.2 Write `scripts/organize_data.py`
Maps all 4 downloaded datasets into the structure `dataset.py` expects:
```
data/train/cleanTrain/      ← from Stego-Images-Dataset clean (4000)
data/train/DCTTrain/        ← from Digital Steganography/dct/ (80% split)
data/train/FFTTrain/        ← from Digital Steganography/fft/ (80% split)
data/train/LSBTrain/        ← from Stego-Images-Dataset stego/ (12000) + Digital Stego lsb/
data/train/PVDTrain/        ← from Stego-pvd-dataset/train/stegoTrain/
data/train/SSB4Train/       ← from Digital Steganography/ssb4/ (80% split)
data/train/SSBNTrain/       ← from Digital Steganography/ssbn/ (80% split)
data/test/cleanTest/        ← Stego-Images-Dataset test/clean/ (2000)
data/test/DCTTest/          ← Digital Steganography/dct/ (10% split)
... etc for all types and splits
data/val/cleanVal/
... etc
```

Rules:
- Digital Steganography has no split → split 80/10/10 deterministically (sorted filenames, fixed seed)
- Exclude `lsb_grayscale/` (not RGB)
- Stego-Images-Dataset test has `stego_b64/` and `stego_zip/` → merge into `LSBTest/`
- PVD dataset: `stegoTrain/` → rename to `PVDTrain/`
- Verify all images are RGB before copying (use `remove_nonrgb.py` logic)
- Print final counts per class per split

### 1.3 Generate custom stego from Landscape 12K (for E6, E7)
Adapt `custom_stego_implement/Train_create_stego.sh` etc. to point to Landscape images.
Output:
```
data/train/CustomLSBTrain/
data/train/CustomPVDTrain/
data/test/CustomLSBTest/
data/test/CustomPVDTest/
data/val/CustomLSBVal/
data/val/CustomPVDVal/
```
Skip Hamming — no batch script needed, no detector will train on it.

---

## Phase 2 — Training Infrastructure (30 min)

### 2.1 Add checkpoint saving to `model/main.py`
After best validation F1, save:
```python
torch.save(model.state_dict(), f"checkpoints/{experiment_id}_best.pt")
```

### 2.2 Add confusion matrix + CSV export to `model/test.py`
Accumulate `(y_pred, y_true)` across batches, then:
```python
sklearn.metrics.confusion_matrix(y_true, y_pred)  # → PNG in results/
sklearn.metrics.classification_report(...)          # → CSV in results/
```

### 2.3 Write `scripts/run_experiments.py`
Runs all 7 experiments sequentially, EfficientNet only:

| ID | Train data | Test data | Type |
|----|-----------|-----------|------|
| E1 | Clean + DCT | same split | Binary |
| E2 | Clean + FFT | same split | Binary |
| E3 | Clean + LSB | same split | Binary |
| E4 | Clean + PVD | same split | Binary |
| E5 | Clean + DCT + FFT + LSB + PVD + SSB4 + SSBN | same | Multi-class |
| E6 | Clean + LSB (Kaggle) | Custom LSB (Landscape) | Cross-tool |
| E7 | Clean + PVD (Kaggle) | Custom PVD (Landscape) | Cross-tool |

Each run saves: `.pt` checkpoint + confusion matrix PNG + metrics CSV.
After all runs: write `results/summary.json` with accuracy/F1 per experiment.

**Start E1 first alone** to validate the full pipeline before committing to all 7.

---

## Phase 3 — Web Backend (2 hours, parallel with training)

### 3.1 `web/stego_engine.py`
Wraps LSB, PVD, Hamming encoders for in-memory use:
- Accepts PIL Image + message string
- Returns PIL Image (no disk writes)
- Raises clear error if message is too long for the image

### 3.2 `web/inference.py`
- Loads `checkpoints/E5_best.pt` (multi-class model) as default
- Supports loading any experiment's checkpoint
- Applies **exact same transform as training** (resize 256×256, float32, normalize)
- Returns `{predicted_class: str, confidence: float, probabilities: dict}`

### 3.3 `web/app.py`
Four Flask routes:
- `POST /api/encode` — image + message + method → stego image download
- `POST /api/detect` — image → prediction JSON
- `POST /api/analyze` — original + stego → pixel difference heatmap PNG
- `GET  /api/research` — serves `results/summary.json`

Input validation on all routes: file type check, size limit, capacity check for encoding.

---

## Phase 4 — Web Frontend (3 hours)

Single-page app, 4 tabs:

### Tab 1 — Encode
- Drag-and-drop image upload
- Message text input
- Method selector: LSB / PVD / Hamming
- Download stego image button

### Tab 2 — Detect
- Drag-and-drop image upload
- Model selector (E5 multi-class default, or per-method binary)
- Animated confidence bars per class
- Predicted class shown prominently

### Tab 3 — Analyze
- Two upload zones: original image + stego image
- Pixel difference heatmap rendered as overlay
- Amplification slider (×10, ×50, ×100 difference magnification)

### Tab 4 — Research
- Accuracy table (E1–E5 results)
- Cross-tool bar chart: E3 in-distribution vs E6 cross-tool (the finding)
- Best model card

### Design: dark mode, glassmorphism cards, purple→teal gradient, Inter font, smooth tab transitions.

---

## Phase 5 — Polish (30 min)

- Error states in UI (wrong file type, message too long)
- Loading spinners for inference
- `README.md` with: what the project does, how to run it, what the cross-tool finding is

---

## Time Budget

| Phase | Wall-clock time | Compute unattended? |
|---|---|---|
| Phase 0: Bug fixes | 30 min | No |
| Phase 1.1–1.2: Data pipeline | 1.5 hours | Partly (script runs itself) |
| Phase 1.3: Custom stego gen | 30 min setup + 1-2 hr compute | Yes — runs while you code |
| Phase 2: Training infra | 30 min | No |
| Training E1–E7 (EfficientNet) | 2–4 hours compute | Yes — runs while you build web |
| Phase 3: Backend | 2 hours | No |
| Phase 4: Frontend | 3 hours | No |
| Phase 5: Polish | 30 min | No |
| **Total active time** | **~8 hours** | |
| **Total wall clock** | **~10 hours** | |

**Key parallelism:** Start training E1 as soon as data is ready. Build the web platform while training runs. Wire research dashboard last (needs results CSVs).

---

## Directory Structure (Final State)

```
steganography/
├── PLAN.md                         ← this file
├── requirements.txt
├── scripts/
│   ├── organize_data.py
│   └── run_experiments.py
├── custom_stego_implement/         ← existing, no changes needed
├── model/                          ← existing, bug fixes only
├── data/
│   ├── train/{cleanTrain, DCTTrain, FFTTrain, LSBTrain, PVDTrain, SSB4Train, SSBNTrain, CustomLSBTrain, CustomPVDTrain}
│   ├── test/{cleanTest, ..., CustomLSBTest, CustomPVDTest}
│   └── val/{cleanVal, ..., CustomLSBVal, CustomPVDVal}
├── checkpoints/                    ← .pt files per experiment
├── results/                        ← CSVs, confusion matrix PNGs, summary.json
└── web/
    ├── app.py
    ├── inference.py
    ├── stego_engine.py
    └── static/
        ├── index.html
        ├── style.css
        └── app.js
```
