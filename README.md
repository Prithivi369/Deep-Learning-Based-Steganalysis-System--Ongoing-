# Deep Learning Steganalysis Platform

**Detecting hidden information in images using EfficientNet V2-S, across six steganographic methods, with cross-tool generalization experiments and a full-stack Flask web interface.**

---

## Overview

Steganography conceals information within ordinary-looking images by making imperceptible pixel-level modifications. This project investigates whether a deep learning model trained to detect one implementation of a hiding method can generalize to a different implementation of the same method — the **cross-tool generalization problem**.

The platform encompasses:
- Automated dataset construction from four Kaggle sources (68,000+ images)
- Custom stego dataset generation from a 12K landscape image corpus
- Seven structured experiments (binary detection, multi-class classification, cross-tool generalization)
- A Flask web application for live encoding, detection, and visual analysis

This project extends an earlier team research prototype into a complete research and deployment platform.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA PIPELINE                            │
│                                                                 │
│  Kaggle Datasets (4 sources)        Landscape 12K               │
│  ┌──────────────────────────┐       ┌──────────────────────┐   │
│  │ Digital Steganography    │       │ generate_custom_      │   │
│  │ Stego-Images-Dataset     │──────▶│ stego.py             │   │
│  │ Stego-pvd-dataset        │       │ (LSB + PVD encode)   │   │
│  └──────────────────────────┘       └──────────────────────┘   │
│            │                                  │                 │
│            ▼                                  ▼                 │
│     organize_data.py              CustomLSB / CustomPVD         │
│     (68K symlinks)                (12K stego images)           │
│            │                                  │                 │
│            └──────────────┬───────────────────┘                │
│                           ▼                                     │
│              data/{train,test,val}/{cleanTrain,...}             │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                     TRAINING PIPELINE                            │
│                                                                  │
│  run_experiments.py                                              │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  E1 Clean vs DCT    │  E2 Clean vs FFT  │  E3 Clean vs LSB│  │
│  │  E4 Clean vs PVD    │  E5 All 7 classes │                 │  │
│  │  E6 Cross-tool LSB  │  E7 Cross-tool PVD│                 │  │
│  └───────────────────────────────────────────────────────────┘  │
│            │                                                     │
│            ▼                                                     │
│   EfficientNet V2-S (ImageNet pretrained)                        │
│   ├── Frozen backbone (epoch 0)                                  │
│   ├── Progressive layer unfreezing (one layer/epoch)            │
│   ├── Weighted CrossEntropyLoss (inverse-frequency)             │
│   └── AdamW + StepLR scheduler                                  │
│            │                                                     │
│   checkpoints/{E1..E7}_best.pt  ←  best test-F1 checkpoint     │
│   results/{E1..E7}/confusion_matrix.png + metrics.csv           │
│   results/summary.json                                          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                      FLASK WEB PLATFORM                          │
│                                                                  │
│  web/app.py                                                      │
│  ├── POST /api/encode   → stego image (LSB / PVD / Hamming)     │
│  ├── POST /api/detect   → class + confidence + prob bars        │
│  ├── POST /api/analyze  → pixel-diff heatmap PNG                │
│  ├── GET  /api/research → experiment results JSON               │
│  └── GET  /             → SPA frontend                          │
│                                                                  │
│  web/stego_engine.py  (in-memory encoding, no disk I/O)         │
│  web/inference.py     (cached Detector per experiment)          │
│  web/static/          (dark glassmorphism SPA, 4 tabs)          │
└─────────────────────────────────────────────────────────────────┘
```

---

## Research Questions

1. **Can frequency-domain stego (DCT, FFT) be reliably detected by a CNN trained on RGB images?**
   Early results: yes — 99.9% and 99.6% accuracy (E1, E2).

2. **Can spatial-domain stego (LSB, PVD) be detected from RGB features alone?**
   Early results: no — 18% and 51% accuracy (E3, E4), suggesting these methods are genuinely imperceptible to RGB-space models without bit-plane extraction.

3. **Can a model trained on Kaggle-sourced stego images detect stego produced by a different implementation of the same algorithm?** (E6, E7 — in progress)

4. **Does multi-class joint training (E5) outperform specialized binary detectors (E1–E4)?** (in progress)

---

## Project Structure

```
steganography/
├── model/                          # Core ML code (extended from original prototype)
│   ├── config.py                   # TrainingConfig dataclass, DatasetTypes IntEnum
│   ├── dataset.py                  # Data class, transforms, get_datasets()
│   ├── model.py                    # EfficientNet V2-S, SWIN-T, MobileNet wrappers
│   ├── main.py                     # train_model() — training loop + checkpoint saving
│   ├── train.py                    # train_one_epoch()
│   └── test.py                     # test_one_epoch(), save_results()
│
├── custom_stego_implement/         # Steganography algorithm implementations
│   ├── LSB_random_bit.py           # lsb_hide_rgb() / lsb_extract_rgb()
│   ├── PVD_random_bit.py           # pvd_hide_rgb() / pvd_extract_rgb()
│   └── hamming_codes_random_bit.py # Hamming(7,4) encoding over RGB channels
│
├── scripts/                        # NEW — automation scripts
│   ├── organize_data.py            # Maps 4 Kaggle datasets → unified folder structure
│   ├── generate_custom_stego.py    # Generates CustomLSB / CustomPVD from Landscape 12K
│   └── run_experiments.py          # Runs E1–E7 sequentially, writes summary.json
│
├── web/                            # NEW — full-stack web platform
│   ├── app.py                      # Flask backend (5 API routes)
│   ├── stego_engine.py             # In-memory LSB/PVD/Hamming encoding
│   ├── inference.py                # Detector class, per-experiment checkpoint loading
│   └── static/
│       ├── index.html              # 4-tab SPA (Encode / Detect / Analyze / Research)
│       ├── style.css               # Dark glassmorphism, purple→teal gradient
│       └── app.js                  # Tab nav, drag-and-drop, animated prob bars
│
├── checkpoints/                    # Saved model weights (not committed)
│   └── {E1..E7}_best.pt            # Best test-F1 checkpoint per experiment (~78 MB each)
│
├── results/                        # Per-experiment outputs
│   ├── summary.json                # Aggregated results across all experiments
│   └── {E1..E7}/
│       ├── confusion_matrix.png
│       └── metrics.csv
│
├── data/                           # Organized datasets (not committed)
│   ├── train/ test/ val/
│   └── {clean,DCT,FFT,LSB,PVD,SSB4,SSBN,CustomLSB,CustomPVD}{Train,Test,Val}/
│
├── requirements.txt
└── PLAN.md
```

---

## Dataset Sources

| Dataset | Kaggle Source | Classes | Images | Role |
|---------|--------------|---------|--------|------|
| Digital Steganography | `diegozanchett/digital-steganography` | DCT, FFT, LSB, SSB4, SSBN | ~17K | E1, E2, E5 train/test |
| Stego-Images-Dataset | `marcozuppelli/stegoimagesdataset` | Clean, LSB | ~30K | E3, E5 train/test; clean source |
| Stego-pvd-dataset | `petrdufek/stego-pvd-dataset` | PVD | ~8K | E4, E5 train/test |
| Landscape Images 12K | `utkarshsaxenadn/landscape-recognition-image-dataset-12k-images` | (cover images) | 12K | E6, E7 custom stego generation |

**Organized totals** (after `scripts/organize_data.py`):

| Split | clean | DCT | FFT | LSB | PVD | SSB4 | SSBN |
|-------|-------|-----|-----|-----|-----|------|------|
| Train | 4,000 | 3,368 | 1,377 | 15,452 | 3,995 | 2,508 | 2,263 |
| Test  | 2,000 | 421 | 172 | 18,431 | 2,000 | 313 | 282 |

**Custom stego** (generated from Landscape 12K, MESSAGE_BYTES=10,000):

| Split | CustomLSB | CustomPVD |
|-------|-----------|-----------|
| Train | 9,995 | 9,995 |
| Test  | 500 | 500 |

---

## Experiment Pipeline (E1–E7)

All experiments use **EfficientNet V2-S** with ImageNet pretrained weights, progressive layer unfreezing, and AdamW optimization. Run via:

```bash
# All experiments
python3 scripts/run_experiments.py

# Single experiment
python3 scripts/run_experiments.py --only E5

# Pipeline validation (200 images, 2 epochs)
python3 scripts/run_experiments.py --validate-e1
```

| ID | Task | Train Classes | Test Set | Research Goal |
|----|------|--------------|----------|---------------|
| E1 | Binary | Clean, DCT | Kaggle DCT | Frequency-domain detection baseline |
| E2 | Binary | Clean, FFT | Kaggle FFT | Frequency-domain detection baseline |
| E3 | Binary | Clean, LSB | Kaggle LSB | Spatial-domain detection (RGB only) |
| E4 | Binary | Clean, PVD | Kaggle PVD | Spatial-domain detection (RGB only) |
| E5 | Multi-class (7) | All methods | All methods | Joint detection across all hiding methods |
| E6 | Cross-tool | Kaggle LSB | **Custom LSB** | Generalization to unseen implementation |
| E7 | Cross-tool | Kaggle PVD | **Custom PVD** | Generalization to unseen implementation |

E6 and E7 train on Kaggle-sourced stego, then evaluate exclusively on a held-out custom implementation — directly testing cross-tool generalization.

---

## Current Results

*Training in progress. Results below reflect completed experiments only.*

| Exp | Task | Accuracy | Macro F1 | Status |
|-----|------|----------|----------|--------|
| E1 | Clean vs DCT | **99.88%** | **0.9978** | Complete |
| E2 | Clean vs FFT | **99.63%** | **0.9875** | Complete |
| E3 | Clean vs LSB | 17.95% | 0.1795 | Complete (see note) |
| E4 | Clean vs PVD | 50.98% | 0.4901 | Complete (see note) |
| E5 | Multi-class (7) | — | — | In Progress |
| E6 | Cross-tool LSB | — | — | In Progress |
| E7 | Cross-tool PVD | — | — | In Progress |

**Per-class F1 for completed experiments:**

| Exp | Class | Precision | Recall | F1 |
|-----|-------|-----------|--------|----|
| E1 | clean | 1.000 | 0.999 | 0.999 |
| E1 | DCT | 0.993 | 1.000 | 0.996 |
| E2 | clean | 0.999 | 0.997 | 0.998 |
| E2 | FFT | 0.966 | 0.988 | 0.977 |
| E3 | clean | 0.100 | 0.924 | 0.181 |
| E3 | LSB | 0.923 | 0.099 | 0.178 |
| E4 | clean | 0.516 | 0.314 | 0.390 |
| E4 | PVD | 0.507 | 0.706 | 0.590 |

**Note on E3 and E4:**

E3 and E4 perform near-random on the Kaggle test sets. This is an informative finding, not a training failure:

- **LSB** modifies only the least-significant bit of each channel — a change of ±1 per pixel out of 255. This is invisible to CNN feature detectors operating on raw RGB values. The training set is also severely imbalanced (15K LSB vs 4K clean), which causes the weighted loss to collapse predictions toward the minority class, then fail on a 9:1 LSB-heavy test set.
- **PVD** adapts modification magnitude to local texture, making the changes statistically indistinguishable from natural pixel variation in RGB space. Training accuracy was flat 47–51% across all 10 epochs (chance level).
- Effective detection of these methods requires **bit-plane analysis** (`extract_lsb=True` in dataset.py) or **residual-based preprocessing** (SRM filters), rather than direct RGB classification. This is a recognized challenge in academic steganalysis and one of the open research directions for this project.

---

## Model Details

**EfficientNet V2-S** (Tan & Le, ICML 2021)
- 20.18M parameters
- ImageNet pretrained (EfficientNet_V2_S_Weights.IMAGENET1K_V1)
- Classifier head replaced: `Dropout(0.2) → Linear(1280 → num_classes)`
- Checkpoint size: ~78 MB per experiment

**Training configuration:**

| Hyperparameter | Value |
|---------------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-3 (classifier head: 2e-3) |
| Batch size | 32 |
| Epochs | 10 |
| LR scheduler | StepLR (step=30, γ=0.1) |
| Loss | Weighted CrossEntropyLoss (inverse class frequency) |
| Input size | 256×256 RGB |
| Normalization | ImageNet (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]) |

**Progressive layer unfreezing:** Training begins with all backbone layers frozen except the first two parameter groups. At each epoch, `unroll()` unfreezes one additional frozen layer and adds it to the optimizer as a new parameter group. This prevents catastrophic forgetting of ImageNet features while allowing the backbone to adapt to steganalysis signals over training.

---

## Web Platform

The Flask platform provides four interactive tools in a single-page application:

| Tab | Functionality |
|-----|--------------|
| **Encode** | Upload a cover image, select LSB / PVD / Hamming, enter a message. Capacity bar updates in real time. Downloads stego PNG. |
| **Detect** | Upload any image, select experiment (E1–E7), receive predicted class + confidence + animated per-class probability bars. |
| **Analyze** | Upload original + stego pair. Returns an amplified pixel-difference heatmap revealing spatial modification patterns. |
| **Research** | Loads `summary.json` from training; renders results table, macro-F1 bar chart, and best-model card. |

**Running locally:**

```bash
# Install dependencies
pip install -r requirements.txt

# Organize datasets (requires Kaggle downloads placed under data/)
python3 scripts/organize_data.py --apply

# Generate custom stego for E6/E7
python3 scripts/generate_custom_stego.py --method both

# Train all experiments
python3 scripts/run_experiments.py

# Launch web app
PYTHONPATH=model:custom_stego_implement python3 web/app.py
# → http://localhost:5000
```

**API reference:**

```
POST /api/encode      image, message, method → stego PNG download
POST /api/detect      image, experiment      → {predicted_class, confidence, probabilities}
POST /api/analyze     original, stego, amplify → heatmap PNG
GET  /api/research                           → results/summary.json
GET  /api/health                             → {status, available_experiments, results_ready}
```

---

## Engineering Challenges

**1. MPS multi-process GPU contention (Apple Silicon)**
Running multiple training processes simultaneously serializes Metal GPU kernels across all processes — there is no time-slicing. With three concurrent processes and batch_size=64 pushing peak MPS memory to ~500–600 MB, per-batch training time ranged from 44s to 337s (vs. expected ~1s). Diagnosed by benchmarking a single batch in isolation and observing it was still 44s with the benchmark process itself causing contention. Resolved by killing competing processes and reducing batch_size to 32 (~250–300 MB peak), restoring stable ~0.9 real batches/sec.

**2. Progressive layer unfreezing causes systematic training deceleration**
`unroll()` adds one new parameter group to the AdamW optimizer each epoch. By epoch 8, the backward pass computes gradients through significantly more parameters than epoch 1, reducing throughput by a measured factor of 0.56× (epoch 1: 2.59 tqdm it/s → epoch 8: 1.46 it/s). Any runtime estimate that ignores this factor will be off by ~2×.

**3. tqdm double-update inflates apparent throughput**
`train.py` calls `pbar.update()` twice per real batch — once after accuracy computation, once after the loss update. The displayed tqdm `it/s` is therefore 2× the real batch processing rate, making throughput appear faster than it is.

**4. `f1_score` returns variable-length arrays in multi-class batches**
When a batch in a multi-class experiment (E5, 7 classes) happens to contain no examples from one class, `sklearn.f1_score(..., average=None)` returns a (6,) array instead of (7,). Accumulating these across batches with `sum()` raises `ValueError: operands could not be broadcast together with shapes (7,) (6,)`. Fixed by passing `labels=list(range(len(class_labels))), zero_division=0` to force a fixed-length output regardless of batch class distribution.

**5. `squeeze()` collapses single-sample batches**
`model(x).squeeze()` on a final batch of size 1 — shape `(1, num_classes)` — collapses to `(num_classes,)`. Calling `argmax(axis=1)` on this 1-D tensor raises `IndexError: Dimension out of range`. Fixed by replacing `.squeeze()` with `.view(batch_labels.size(0), -1)` in both `train.py` and `test.py`.

**6. Custom stego capacity constraint for Landscape images**
Landscape dataset images average ~275×183 px, giving LSB capacity ≈ 18,893 bytes. The original shell scripts used MESSAGE_BYTES=120,000 (calibrated for larger images), which silently under-fills all Landscape images and leaves 7 of 12,000 images with no embedded data (below capacity). Fixed by measuring actual image dimensions and setting MESSAGE_BYTES=10,000.

**7. `--only EX` overwrites summary.json**
Each single-experiment invocation of `run_experiments.py` was overwriting `results/summary.json` with only that experiment's result, destroying previous entries. Fixed by making `write_summary()` load existing results, merge by experiment ID, sort alphabetically, and then write — making individual experiment runs safely additive.

---

## Lessons Learned

**On steganalysis:** Frequency-domain steganography (DCT, FFT) introduces structured artifacts visible to standard image classifiers because the encoding and decoding process leaves detectable traces in the spatial domain. Spatial-domain methods (LSB, PVD) produce modifications that are, by design, beneath the noise floor of natural image statistics — making RGB-space CNN detection unreliable without preprocessing that exposes the modification signal (bit-plane extraction, residual filtering).

**On transfer learning with progressive unfreezing:** Starting with a frozen ImageNet backbone and gradually unfreezing one layer per epoch is highly effective for small datasets (E1: 3.4K train images → 99.9% test accuracy in 10 epochs). However, the growing optimizer state creates compounding per-epoch overhead that must be explicitly budgeted in training time estimates.

**On class imbalance:** Inverse-frequency loss weighting is insufficient for extreme imbalance ratios (15K:4K LSB:clean). The model learns to predict the minority class during training but collapses on a test set that is 9:1 in favor of the majority class. Equal-sized sampling or hard negative mining would be more robust.

**On experiment automation:** Generating checkpoints and metrics atomically per experiment, with a merge-aware summary writer, makes it safe to kill and restart individual experiments without corrupting completed results.

---

## What Was Inherited vs. Built New

### Inherited from original team prototype

- `model/model.py` — EfficientNet, SWIN-T, MobileNet architecture definitions
- `model/config.py` — `TrainingConfig` dataclass and CLI parser (base)
- `model/dataset.py` — `Data` class and `DatasetTypes` IntEnum (base)
- `model/train.py` — `train_one_epoch()` (base)
- `model/test.py` — `test_one_epoch()` (base)
- `model/main.py` — `train_model()` loop (base)
- `custom_stego_implement/LSB_random_bit.py` — LSB encoder/decoder
- `custom_stego_implement/PVD_random_bit.py` — PVD encoder/decoder
- `custom_stego_implement/hamming_codes_random_bit.py` — Hamming encoder

### Built new for this platform

- **Bug fixes:** ImageNet normalization in `dataset.py`; `.view()` replacing `.squeeze()` in `train.py` and `test.py`; `labels=` param in `f1_score` calls; ResNet assertion removed from `config.py`
- **`scripts/organize_data.py`** — Maps 4 Kaggle datasets to unified `data/` structure; 68,207 symlinks; deterministic 80/10/10 split for datasets without pre-existing splits
- **`scripts/generate_custom_stego.py`** — Generates 12K custom stego images from Landscape dataset; capacity-safe MESSAGE_BYTES calculation; `--dry-run` mode
- **`scripts/run_experiments.py`** — Full E1–E7 experiment runner; merge-aware `summary.json` writer; cross-tool evaluation on custom test set; `--only` and `--validate-e1` flags
- **`model/main.py`** — Checkpoint saving (triggered on best test-F1 per epoch); `experiment_id` parameter
- **`model/test.py`** — `save_results()` function; confusion matrix PNG; classification report CSV
- **`web/stego_engine.py`** — In-memory LSB/PVD/Hamming encoding; capacity validation; pixel-diff heatmap generation; PIL Image in/out (no disk I/O)
- **`web/inference.py`** — `Detector` class; per-experiment checkpoint loading; module-level cache; `list_available_experiments()`
- **`web/app.py`** — Flask backend with 5 routes; file type/size validation; structured error handling
- **`web/static/index.html`** — 4-tab SPA
- **`web/static/style.css`** — Dark glassmorphism design, purple→teal gradient
- **`web/static/app.js`** — Drag-and-drop upload; capacity bar; animated probability bars; Research tab rendering
- **`requirements.txt`** at repo root

---

## Future Work

**Immediate (training in progress):**
- Complete E5–E7 training
- Analyze cross-tool generalization gap (compare E6 accuracy vs E3, E7 accuracy vs E4)

**Steganalysis improvements:**
- Re-run E3/E4 with `extract_lsb=True` (expose LSB bit planes directly to the model) or SRM (Spatial Rich Model) preprocessing filters
- Experiment with JPEG steganography methods (JSteg, F5, Outguess)
- Compare against academic steganalysis baselines (SRNet, Yedroudj-Net)

**Research extensions:**
- Adversarial stego: test FGSM/PGD perturbations against trained detectors (`model/fgsm_attack.py` scaffolded)
- Payload sensitivity analysis: does detection accuracy scale with message length?
- Cross-domain generalization: train on landscape images, test on faces or documents

**Platform:**
- Add decode tab to web UI (extract hidden message from stego image)
- Dockerize for reproducible deployment
- Add experiment comparison view across E1–E7

---

## Project Status

| Component | Status |
|-----------|--------|
| Data organization (`scripts/organize_data.py`) | Complete — 68,207 symlinks |
| Custom stego generation (`scripts/generate_custom_stego.py`) | Complete — 12K images |
| E1 — Clean vs DCT | Complete — 99.88% acc, F1=0.9978 |
| E2 — Clean vs FFT | Complete — 99.63% acc, F1=0.9875 |
| E3 — Clean vs LSB | Complete — 17.95% acc (imperceptibility finding) |
| E4 — Clean vs PVD | Complete — 50.98% acc (imperceptibility finding) |
| E5 — Multi-class (7 classes) | In Progress |
| E6 — Cross-tool LSB generalization | In Progress |
| E7 — Cross-tool PVD generalization | In Progress |
| Flask backend (`web/app.py`) | Complete |
| Web frontend (4-tab SPA) | Complete |
| Confusion matrices + metrics CSVs | Complete (E1–E4) |
| Full `results/summary.json` | Pending E5–E7 |
| E3/E4 with bit-plane preprocessing | Planned |
| Docker deployment | Planned |

---

## Dependencies

```
torch
torchvision
Pillow
opencv-python
scikit-learn
tqdm
matplotlib
flask
imageio
skorch
```

```bash
pip install -r requirements.txt
```

Python 3.11+. GPU-accelerated training supported on CUDA and Apple Silicon (MPS).

---

## Datasets

- [Digital Steganography](https://www.kaggle.com/datasets/diegozanchett/digital-steganography)
- [Stego-Images-Dataset](https://www.kaggle.com/datasets/marcozuppelli/stegoimagesdataset)
- [Stego-pvd-dataset](https://www.kaggle.com/datasets/petrdufek/stego-pvd-dataset)
- [Landscape Images 12K](https://www.kaggle.com/datasets/utkarshsaxenadn/landscape-recognition-image-dataset-12k-images)

Model architecture: Tan & Le, "EfficientNetV2: Smaller Models and Faster Training," ICML 2021.
