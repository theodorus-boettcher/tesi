# Defect Segmentation Pipeline: HRNet+OCR vs SegFormer on MVTec AD

Thesis project — binary defect segmentation comparing a CNN-based architecture (HRNet+OCR) against a Transformer-based architecture (SegFormer), with a full deployable inference pipeline.

---

## Reference Papers and Dataset

- **SegFormer**: Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021
  — [https://arxiv.org/abs/2105.15203](https://arxiv.org/abs/2105.15203)

- **HRNet**: Sun et al., *Deep High-Resolution Representation Learning for Visual Recognition*, CVPR 2019
  — [https://arxiv.org/abs/1908.07919](https://arxiv.org/abs/1908.07919)

- **OCR**: Yuan et al., *Object-Contextual Representations for Semantic Segmentation*, ECCV 2020
  — [https://arxiv.org/abs/1909.11065](https://arxiv.org/abs/1909.11065)

- **MVTec AD Dataset**: Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019
  — [https://www.mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

## What Has Been Done

### 1. Model Implementations

- **SegFormer-B2** — Transformer-based encoder (Mix Transformer) with lightweight MLP decoder. Uses Hugging Face `transformers` as backbone.
- **HRNet-W48 + OCR** — CNN-based multi-resolution encoder with Object-Contextual Representation head. Implemented from scratch in PyTorch.
- Both models share a common `BaseSegmentationModel` interface for uniform training and evaluation.

### 2. Training Infrastructure

- Unified `Trainer` class supporting both architectures with: early stopping, checkpoint saving, configurable loss (BCE + Dice), learning rate scheduling, and metric logging.
- YAML-based configuration system (per-category, per-model configs).
- Data pipeline using Albumentations for augmentations, with train/val/test split generation across all 15 MVTec AD categories.
- Google Colab notebook (`notebooks/train_colab.ipynb`) for cloud training with Google Drive integration.

### 3. Evaluation

- **Custom metrics**: IoU, Dice, F1, Precision, Recall — computed at a fixed threshold.
- **MVTec official evaluation**: AU-PRO (pixel-level localization) and AU-ROC (image-level classification) via the official MVTec toolkit. An adapter script generates softmax probability maps as `.tiff` files in the format expected by the toolkit.
- **Statistical model comparison**: side-by-side comparison script with per-category breakdowns.

### 4. Computational Benchmarking

- Profiling script that measures: inference latency (ms/image), throughput (images/sec), FLOPs, total and trainable parameters, peak GPU memory, and checkpoint size.
- Covers both segmentation models and the router, to report full pipeline cost.

### 5. Category Router

- **MobileNetV3-Small** classifier trained on normal (`train/good/`) images from all 15 MVTec AD categories.
- Given a new image, predicts which product category it belongs to, so the correct segmentation model can be loaded.
- Confidence thresholding to reject ambiguous inputs.

### 6. Inference Pipeline

- `Inspector` class orchestrates the full flow: image in → router classifies category → model manager loads the right segmentation checkpoint (LRU-cached) → segmentation inference → returns defect mask + metadata.
- Handles edge cases: unknown category, low confidence, missing checkpoints.

### 7. REST API

- **FastAPI** service with three endpoints:
  - `POST /inspect` — upload an image, get back category classification + base64-encoded defect mask + defect area percentage.
  - `GET /health` — health check.
  - `GET /models` — list available models and their loaded/unloaded status.
- Supports manual category override to bypass the router.

### 8. Docker Deployment

- Single-container `Dockerfile` (based on `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`).
- `docker-compose.yml` with GPU support via NVIDIA Container Toolkit.
- Model checkpoints mounted as volumes (not baked into the image).
- Configurable via environment variables (`PIPELINE_CONFIG`, `PORT`, `LOG_LEVEL`).

---

## Repository Structure

```
tesi/
├── configs/                    # YAML configuration files
├── data/                       # Dataset loading, transforms, split generation
├── models/                     # SegFormer and HRNet+OCR implementations
├── training/                   # Unified trainer with early stopping & logging
├── evaluation/                 # Metrics (IoU, Dice, F1) and model comparison
├── mvtec_ad_evaluation/        # Official MVTec evaluation toolkit (unmodified)
├── scripts/                    # CLI: train, evaluate, benchmark, compare
├── router/                     # MobileNetV3-Small category classifier
├── pipeline/                   # Inspector + LRU-cached model manager
├── api/                        # FastAPI service (main, routes, schemas)
├── notebooks/                  # Google Colab training notebook
├── docs/                       # Internal documentation (thesis outline, notes)
├── tests/                      # Unit tests
├── Dockerfile                  # Inference container
├── docker-compose.yml          # Docker Compose with GPU support
├── requirements.txt            # Python dependencies
└── PLAN.md                     # Development plan and design decisions
```

---

## What Remains To Be Done

1. **Train on all 15 categories** — models have been implemented and validated; full training across all MVTec AD categories needs to be run (planned on Colab with GPU).
2. **Collect and analyze results** — run evaluation (custom metrics + MVTec official) and benchmarking on all trained models; produce comparison tables and visualizations for the thesis.
3. **Write the thesis document** — the outline is prepared (see `docs/thesis_outline.md`); writing covers two parts:
   - *Part I*: research and experimental comparison (background, models, dataset, results, analysis).
   - *Part II*: system design and deployment (pipeline, API, Docker).

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch >= 2.0, Hugging Face Transformers |
| Data Augmentation | Albumentations |
| API | FastAPI + Uvicorn |
| Containerization | Docker + NVIDIA Container Toolkit |
| Benchmarking | thop (FLOPs), custom profiling |
| Evaluation | scikit-learn, official MVTec toolkit |
| Training Environment | Google Colab (GPU) |
