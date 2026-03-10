# Project Plan

## Goal

Build a defect inspection system that:
1. Classifies which product is in the image (router)
2. Runs the appropriate defect segmentation model
3. Returns defect mask + metadata
4. Is containerized with Docker for deployment
5. Is evaluated with both custom metrics and the official MVTec benchmark

---

## Final Folder Structure

```
tesi/
├── configs/                    # YAML configs for training & pipeline
├── data/                       # Dataset loading & preprocessing
├── models/                     # SegFormer, HRNet+OCR architectures
├── training/                   # Training loop, losses, logging
├── evaluation/                 # Our metrics, comparison, visualization
├── mvtec_ad_evaluation/        # Official MVTec evaluation toolkit (untouched)
├── scripts/                    # train.py, evaluate.py, compare_models.py
│   ├── evaluate_mvtec.py       # Adapter: model -> .tiff maps -> MVTec toolkit
│   └── benchmark.py            # Computational cost profiling
├── notebooks/                  # Colab training notebook
├── tests/                      # Unit tests
│
├── router/                     # Category classifier
│   ├── classifier.py           # MobileNetV3 classifier + predict()
│   ├── dataset.py              # Router dataset
│   └── train_router.py         # Train the classifier
│
├── pipeline/                   # Inference pipeline
│   ├── inspector.py            # Orchestrates router -> segmentation
│   └── model_manager.py        # Lazy loading + LRU cache for models
│
├── api/                        # FastAPI service
│   ├── main.py                 # App entrypoint
│   ├── routes.py               # POST /inspect, GET /health, GET /models
│   └── schemas.py              # Request/response models
│
├── Dockerfile                  # Single inference container
├── docker-compose.yml          # Docker Compose with GPU support
├── PLAN.md
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Phases

### Phase 1 — Router (Category Classifier)

- [x] Train a lightweight classifier (MobileNetV3-Small) on MVTec categories
- [x] Uses `train/good/` images from each category (normal images only)
- [x] 15-class classification: bottle, cable, capsule, ..., zipper
- [x] Output: predicted category + confidence score
- [x] Reject below confidence threshold (flag as "unknown")
- [x] Save trained router checkpoint

### Phase 2 — Pipeline (Inspector)

- [x] `model_manager.py` — loads segmentation checkpoints on demand, LRU cache to limit GPU memory
- [x] `inspector.py` — full pipeline: receive image → router classifies → load correct segmentation model → run inference → return result
- [x] Handles edge cases: unknown category, low confidence, missing model checkpoint
- [x] Returns: category, confidence, defect mask, defect area percentage

### Phase 3 — API (FastAPI)

- [x] `POST /inspect` — upload image, get back classification + defect mask
- [x] `POST /inspect?category=bottle` — skip router, specify category manually
- [x] `GET /health` — health check
- [x] `GET /models` — list available models and their status (loaded/unloaded)
- [x] JSON responses with base64-encoded mask

### Phase 4 — Docker

- [x] Single `Dockerfile` for the inference service (API + router + segmentation models)
- [x] `docker-compose.yml` for easy startup
- [x] Models mounted as a volume — checkpoints not baked into image
- [x] GPU support via nvidia-container-toolkit
- [x] Environment variables for config (confidence threshold, cache size, port)

### Phase 5 — Computational Cost Benchmarking

- [x] Write `scripts/benchmark.py` — profiles both models on the same hardware
- [x] **Training cost** (logged automatically during training):
  - Total training time
  - Time per epoch
  - Peak GPU memory usage
- [x] **Inference cost** (measured by benchmark script):
  - Latency per image (ms) — averaged over N runs, with warmup
  - Throughput (images/sec)
  - Peak GPU memory during inference
  - FLOPs (floating point operations per forward pass)
- [x] **Model size**:
  - Total parameters
  - Trainable parameters
  - Checkpoint file size on disk
- [x] Output: `benchmark_results.json` + comparison table in the notebook
- [x] Include router model in the benchmark (to show full pipeline cost)

### Phase 6 — MVTec Official Evaluation Integration

- [x] Keep `mvtec_ad_evaluation/` as-is (official code, don't modify)
- [x] Write `scripts/evaluate_mvtec.py` — adapter script that:
  - Loads a trained model + config
  - Runs inference on the test set
  - Saves **softmax probability maps** (defect class) as `.tiff` files (format MVTec expects)
  - Calls the MVTec evaluation toolkit
- [x] Outputs AU-PRO (pixel localization) and AU-ROC (image classification) alongside our IoU/Dice/F1
- [x] Add `tifffile` to requirements.txt
- [x] Two metric sets reported in thesis:
  - **Segmentation metrics** (ours): IoU, Dice, F1, Precision, Recall — measures quality at a fixed threshold
  - **Anomaly detection metrics** (MVTec official): AU-PRO, AU-ROC — measures ranking quality across all thresholds

### Phase 7 — Colab Notebook Update

- [x] Update `train_colab.ipynb` with all bug fixes applied
- [x] Add cells for training the router classifier
- [x] Add cells for training on multiple categories (loop)
- [x] Add cells for MVTec official evaluation
- [x] Add cells for computational cost benchmarking
- [x] Ensure results are saved to Google Drive

### Phase 8 — Cleanup & Documentation

- [x] Remove: `ARCHITECTURE.md`, `GETTING_STARTED.md`, `setup.py` (replaced by Docker)
- [x] Update `README.md` — project overview, how to train, how to deploy
- [x] Update `requirements.txt` — add fastapi, uvicorn, tifffile, etc.
- [x] Final clean structure

---

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Router model | MobileNetV3-Small | Fast, lightweight, 15 classes is trivial |
| Segmentation model | SegFormer-B2 (winner) or HRNet+OCR | Based on comparison results |
| Model loading | Lazy + LRU cache | Can't fit 15 models in GPU at once |
| API framework | FastAPI | Async, auto-docs, lightweight |
| Containerization | Single container | Simpler for thesis, one GPU |
| Confidence threshold | 0.8 default (configurable) | Reject ambiguous classifications |
| MVTec evaluation | Official toolkit + adapter | Academic standard, adds credibility |
| Anomaly maps format | Softmax probabilities as .tiff | Required by MVTec toolkit |

---

### Phase 9 — Colab Drive Saving & Streaming Fix

- [x] Rewrote `save_to_drive()`: checkpoint verification, color-name routing via `COLOR_MAP`, post-copy file count + size, `manifest.json` update
- [x] Added `COLOR_MAP`: 31 entries mapping each experiment name to a unique color folder name on Drive
- [x] Added `run_training()`: wraps subprocess call, checks exit code, returns True/False
- [x] Wrapped all training cells (bottle SegFormer, bottle HRNet, router, all-categories loop) with `run_training()` guard
- [x] Fixed all-categories loop: uses `run_training()` instead of `!python` f-string, adds `results_log` summary table
- [x] Fixed final catch-all cell: uses `COLOR_MAP` loop instead of `os.listdir`, prints `[OK]`/`[MISSING]`
- [ ] **PENDING**: Fix `run_training()` to stream output live — currently uses `subprocess.run()` which buffers all output until process ends. Fix: replace with `subprocess.Popen` + line-by-line stdout iteration. Only `run_training()` in the setup cell needs changing.

#### Colab session notes
- Dataset zips extract with extra `tesi/` nesting → `mvtec_ad` lands at `/content/tesi/tesi/mvtec_ad/`. Fix: run the move cell after extraction.
- `python -u` flag alone does NOT fix streaming in Colab — must use `Popen`.

---

## What Already Works

- [x] SegFormer and HRNet+OCR model implementations
- [x] Training pipeline with early stopping, checkpointing, logging
- [x] Evaluation script with metrics (IoU, Dice, F1, Precision, Recall)
- [x] Model comparison and statistical testing
- [x] Colab notebook for cloud training (all categories)
- [x] Git repository initialized
- [x] MVTec official evaluation toolkit available
- [x] Router (MobileNetV3-Small category classifier)
- [x] Inference pipeline (Inspector + ModelManager)
- [x] FastAPI REST API
- [x] Docker containerization
- [x] Computational benchmarking
- [x] MVTec official evaluation adapter (AU-PRO, AU-ROC)
