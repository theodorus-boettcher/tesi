# Defect Segmentation: SegFormer-B2 vs HRNet-W48+OCR on MVTec AD

Bachelor's thesis — experimental comparison of a Transformer-based architecture (SegFormer-B2) against a CNN-based architecture (HRNet-W48+OCR) for supervised defect segmentation on the MVTec Anomaly Detection benchmark, with a full deployable inference pipeline.

**Thesis**: [Confronto sperimentale tra modelli CNN e Transformer per la segmentazione semantica di difetti industriali](docs/boettcher%205210726.pdf) — Theodorus Boettcher, Università Cattolica del Sacro Cuore, A.A. 2025/2026

---

## Results

Evaluated on 13 categories of MVTec AD under identical training conditions.

| Model | mIoU | mDice | Parameters |
|---|---|---|---|
| **SegFormer-B2** | **0.712** | **0.809** | 27.4M |
| HRNet-W48+OCR | 0.565 | 0.686 | 70.5M |

SegFormer-B2 outperforms HRNet-W48+OCR on 12 of 13 categories with fewer parameters and shorter training time. The only reversal is on *transistor*, where localised and geometrically compact defects favour the inductive bias of convolutional networks.

---

## Reference Papers

- **SegFormer**: Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021 — [arxiv.org/abs/2105.15203](https://arxiv.org/abs/2105.15203)
- **HRNet**: Sun et al., *Deep High-Resolution Representation Learning for Visual Recognition*, CVPR 2019 — [arxiv.org/abs/1908.07919](https://arxiv.org/abs/1908.07919)
- **OCR**: Yuan et al., *Object-Contextual Representations for Semantic Segmentation*, ECCV 2020 — [arxiv.org/abs/1909.11065](https://arxiv.org/abs/1909.11065)
- **MVTec AD**: Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019 — [mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

## Repository Structure

```
tesi/
├── configs/                    # YAML configuration files (per-model, per-category)
├── data/                       # Dataset loading, Albumentations transforms, split generation
├── models/                     # SegFormer-B2 and HRNet-W48+OCR implementations
│   ├── segformer/              # Mix Transformer encoder + MLP decoder (HuggingFace backbone)
│   └── hrnet_ocr/              # Multi-resolution CNN encoder + OCR head (PyTorch from scratch)
├── training/                   # Unified Trainer: early stopping, checkpointing, logging
├── evaluation/                 # IoU/Dice/F1/Precision/Recall metrics + comparison scripts
├── mvtec_ad_evaluation/        # Official MVTec evaluation toolkit (unmodified)
├── scripts/                    # CLI: train.py, evaluate.py, benchmark.py, compare_models.py
├── router/                     # MobileNetV3-Small category classifier
├── pipeline/                   # Inspector + LRU-cached model manager
├── api/                        # FastAPI service (POST /inspect, GET /health, GET /models)
├── notebooks/                  # Google Colab training notebook (Drive integration)
├── docs/                       # Thesis PDF and figures
├── analysis/                   # Per-category metrics visualisations
├── tests/                      # Unit tests
├── Dockerfile                  # Inference container (pytorch/pytorch:2.1.0-cuda12.1)
├── docker-compose.yml          # Docker Compose with GPU support
└── requirements.txt            # Python dependencies
```

---

## Setup

```bash
pip install -r requirements.txt
```

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and place it at `mvtec_ad/`.

---

## Training

```bash
# Generate train/val/test splits
python data/prepare_splits.py --data-dir mvtec_ad --output-dir splits --mode per_category

# Train SegFormer on a category
python scripts/train.py --config configs/bottle_segformer.yaml

# Train HRNet+OCR on a category
python scripts/train.py --config configs/bottle_hrnet_ocr.yaml
```

For cloud training across all categories, use `notebooks/train_colab.ipynb` (Google Colab + Drive).

---

## Evaluation

```bash
# Custom metrics (IoU, Dice, Precision, Recall)
python scripts/evaluate.py --config configs/bottle_segformer.yaml --checkpoint path/to/model.pth

# Side-by-side model comparison
python scripts/compare_models.py --category bottle --output-dir results/

# Computational benchmarking (latency, FLOPs, memory)
python scripts/benchmark.py --config configs/bottle_segformer.yaml
```

---

## Inference API

```bash
# Docker
docker-compose up

# Or directly
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/inspect \
  -F "file=@image.png" \
  -F "category=bottle"
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | PyTorch >= 2.0, Hugging Face Transformers |
| Data Augmentation | Albumentations |
| API | FastAPI + Uvicorn |
| Containerization | Docker + NVIDIA Container Toolkit |
| Benchmarking | thop (FLOPs), custom profiling |
| Evaluation | scikit-learn, official MVTec toolkit |
| Training Environment | Google Colab (GPU) |
