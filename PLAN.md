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
├── configs/                    # YAML configs for training
├── data/                       # Dataset loading & preprocessing
├── models/                     # SegFormer, HRNet+OCR architectures
├── training/                   # Training loop, losses, logging
├── evaluation/                 # Our metrics, comparison, visualization
├── mvtec_ad_evaluation/        # Official MVTec evaluation toolkit (untouched)
├── scripts/                    # train.py, evaluate.py, compare_models.py
│   ├── evaluate_mvtec.py       # NEW — adapter: model → .tiff maps → MVTec toolkit
│   └── benchmark.py            # NEW — computational cost profiling
├── notebooks/                  # Colab training notebook
├── tests/                      # Unit tests
│
├── router/                     # NEW — Category classifier
│   ├── classifier.py           # MobileNetV3 classifier
│   ├── train_router.py         # Train the classifier
│   └── inference.py            # Prediction + confidence
│
├── pipeline/                   # NEW — Inference pipeline
│   ├── inspector.py            # Orchestrates router → segmentation
│   └── model_manager.py        # Lazy loading + LRU cache for models
│
├── api/                        # NEW — FastAPI service
│   ├── main.py                 # App entrypoint
│   ├── routes.py               # POST /inspect, GET /health, etc.
│   └── schemas.py              # Request/response models
│
├── docker/                     # NEW — Docker files
│   ├── Dockerfile              # Single inference container
│   └── docker-compose.yml      # Full stack
│
├── PLAN.md
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Phases

### Phase 1 — Router (Category Classifier)

- [ ] Train a lightweight classifier (MobileNetV3-Small) on MVTec categories
- [ ] Uses `train/good/` images from each category (normal images only)
- [ ] 15-class classification: bottle, cable, capsule, ..., zipper
- [ ] Output: predicted category + confidence score
- [ ] Reject below confidence threshold (flag as "unknown")
- [ ] Save trained router checkpoint

### Phase 2 — Pipeline (Inspector)

- [ ] `model_manager.py` — loads segmentation checkpoints on demand, LRU cache to limit GPU memory
- [ ] `inspector.py` — full pipeline: receive image → router classifies → load correct segmentation model → run inference → return result
- [ ] Handles edge cases: unknown category, low confidence, missing model checkpoint
- [ ] Returns: category, confidence, defect mask, defect area percentage

### Phase 3 — API (FastAPI)

- [ ] `POST /inspect` — upload image, get back classification + defect mask
- [ ] `POST /inspect?category=bottle` — skip router, specify category manually
- [ ] `GET /health` — health check
- [ ] `GET /models` — list available models and their status (loaded/unloaded)
- [ ] JSON responses with base64-encoded mask or downloadable PNG

### Phase 4 — Docker

- [ ] Single `Dockerfile` for the inference service (API + router + segmentation models)
- [ ] `docker-compose.yml` for easy startup
- [ ] Models mounted as a volume (`/models/`) — checkpoints not baked into image
- [ ] GPU support via nvidia-container-toolkit
- [ ] Environment variables for config (confidence threshold, cache size, port)

### Phase 5 — Computational Cost Benchmarking

- [ ] Write `scripts/benchmark.py` — profiles both models on the same hardware
- [ ] **Training cost** (logged automatically during training):
  - Total training time
  - Time per epoch
  - Peak GPU memory usage
- [ ] **Inference cost** (measured by benchmark script):
  - Latency per image (ms) — averaged over N runs, with warmup
  - Throughput (images/sec)
  - Peak GPU memory during inference
  - FLOPs (floating point operations per forward pass)
- [ ] **Model size**:
  - Total parameters
  - Trainable parameters
  - Checkpoint file size on disk
- [ ] Output: `benchmark_results.json` + comparison table in the notebook
- [ ] Include router model in the benchmark (to show full pipeline cost)

### Phase 6 — MVTec Official Evaluation Integration

- [ ] Keep `mvtec_ad_evaluation/` as-is (official code, don't modify)
- [ ] Write `scripts/evaluate_mvtec.py` — adapter script that:
  - Loads a trained model + config
  - Runs inference on the test set
  - Saves **softmax probability maps** (defect class) as `.tiff` files (format MVTec expects)
  - Calls the MVTec evaluation toolkit
- [ ] Outputs AU-PRO (pixel localization) and AU-ROC (image classification) alongside our IoU/Dice/F1
- [ ] Add `tifffile` to requirements.txt
- [ ] Two metric sets reported in thesis:
  - **Segmentation metrics** (ours): IoU, Dice, F1, Precision, Recall — measures quality at a fixed threshold
  - **Anomaly detection metrics** (MVTec official): AU-PRO, AU-ROC — measures ranking quality across all thresholds

### Phase 7 — Colab Notebook Update

- [ ] Update `train_colab.ipynb` with all bug fixes applied
- [ ] Add cells for training the router classifier
- [ ] Add cells for training on multiple categories (loop)
- [ ] Add cells for MVTec official evaluation
- [ ] Add cells for computational cost benchmarking
- [ ] Ensure results are saved to Google Drive

### Phase 8 — Cleanup & Documentation

- [ ] Remove: `ARCHITECTURE.md`, `GETTING_STARTED.md`, `setup.py` (replaced by Docker)
- [ ] Update `README.md` — project overview, how to train, how to deploy
- [ ] Update `requirements.txt` — add fastapi, uvicorn, tifffile, etc.
- [ ] Final git commit with clean structure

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

## What Already Works

- [x] SegFormer and HRNet+OCR model implementations
- [x] Training pipeline with early stopping, checkpointing, logging
- [x] Evaluation script with metrics (IoU, Dice, F1, Precision, Recall)
- [x] Model comparison and statistical testing
- [x] Colab notebook for cloud training (bottle category)
- [x] Git repository initialized
- [x] MVTec official evaluation toolkit available
