# Binary Defect Segmentation: HRNet+OCR vs SegFormer

A comprehensive comparison of CNN-based (HRNet+OCR) and Transformer-based (SegFormer) architectures for binary defect segmentation on the MVTec Anomaly Detection dataset.

![Python](https://img.shields.io/badge/Python-%3E%3D3.8-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D1.9-orange)
![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Model Comparison](#model-comparison)
- [Configuration](#configuration)
- [Model Architectures](#model-architectures)
  - [HRNet+OCR](#hrnetocr)
  - [SegFormer](#segformer)
- [Results](#results)
- [Citation](#citation)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## Overview

This thesis project provides a fair and comprehensive comparison between two state-of-the-art semantic segmentation architectures:

- **HRNet+OCR**: A CNN-based approach that maintains high-resolution representations and uses Object-Contextual Representations for improved segmentation
- **SegFormer**: A Transformer-based architecture combining a hierarchical encoder with a lightweight MLP decoder

### Objectives

- Compare CNN-based vs Transformer-based approaches for industrial defect detection
- Perform binary segmentation (defect vs background) on the MVTec AD dataset
- Evaluate across all 15 MVTec AD categories with consistent experimental settings
- Provide insights into model performance, efficiency, and generalization capabilities

### Dataset

The [MVTec Anomaly Detection (MVTec AD)](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset contains 15 categories of industrial products and textures, each with normal (defect-free) and anomalous (defective) samples with pixel-level ground truth annotations.

---

## Features

- **Unified Training Infrastructure**: Single codebase supporting both HRNet+OCR and SegFormer
- **Pretrained Weights**: Support for ImageNet and ADE20K pretrained weights for transfer learning
- **Fair Comparison**: Identical data splits, augmentation strategies, and evaluation metrics
- **Simple Logging**: Local file-based logging without external service dependencies
- **Comprehensive Metrics**: IoU, Dice, Precision, Recall, F1-score, and per-category analysis
- **Modular Design**: Easy to extend with new models or datasets
- **Reproducibility**: Fixed seeds and documented configurations for reproducible experiments

---

## Repository Structure

```
tesi/
├── configs/                    # Configuration files
│   ├── hrnet_ocr.yaml         # HRNet+OCR configuration
│   ├── segformer.yaml         # SegFormer configuration
│   └── base_config.yaml       # Shared base configuration
│
├── data/                       # Data-related modules
│   ├── __init__.py
│   ├── mvtec_dataset.py       # MVTec AD dataset loader
│   ├── transforms.py          # Data augmentation pipelines
│   └── splits/                # Train/val/test split files
│
├── models/                     # Model implementations
│   ├── __init__.py
│   ├── hrnet_ocr/             # HRNet+OCR architecture
│   │   ├── __init__.py
│   │   ├── hrnet.py           # HRNet backbone
│   │   └── ocr_head.py        # OCR segmentation head
│   └── segformer/             # SegFormer architecture
│       ├── __init__.py
│       ├── mix_transformer.py # MiT encoder
│       └── segformer_head.py  # MLP decoder head
│
├── scripts/                    # Executable scripts
│   ├── train.py               # Training script
│   ├── evaluate.py            # Evaluation script
│   ├── compare_models.py      # Model comparison utilities
│   └── prepare_splits.py      # Dataset split generation
│
├── utils/                      # Utility modules
│   ├── __init__.py
│   ├── metrics.py             # Evaluation metrics
│   ├── losses.py              # Loss functions
│   ├── logger.py              # Logging utilities
│   └── visualization.py       # Result visualization
│
├── checkpoints/               # Saved model checkpoints
├── logs/                      # Training logs
├── results/                   # Evaluation results
│
├── requirements.txt           # Python dependencies
├── setup.py                   # Package setup
└── README.md                  # This file
```

---

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 1.9
- CUDA >= 11.0 (optional, for GPU acceleration)

### Setup

1. **Clone the repository**:

```bash
git clone https://github.com/yourusername/tesi.git
cd tesi
```

2. **Create a virtual environment** (recommended):

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows

# Or using conda
conda create -n tesi python=3.8
conda activate tesi
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

4. **Install the package** (optional, for development):

```bash
pip install -e .
```

---

## Dataset Setup

### Download MVTec AD

1. Visit the official [MVTec AD website](https://www.mvtec.com/company/research/datasets/mvtec-ad)
2. Download the dataset (approximately 4.9 GB)
3. Extract to your preferred location

### Directory Structure

After extraction, ensure the following structure:

```
mvtec_anomaly_detection/
├── bottle/
│   ├── ground_truth/
│   ├── test/
│   └── train/
├── cable/
├── capsule/
├── carpet/
├── grid/
├── hazelnut/
├── leather/
├── metal_nut/
├── pill/
├── screw/
├── tile/
├── toothbrush/
├── transistor/
├── wood/
└── zipper/
```

### Verify Installation

```bash
python -c "from data.mvtec_dataset import MVTecDataset; print('Dataset module loaded successfully')"
```

### Generate Data Splits

```bash
python scripts/prepare_splits.py \
    --data_root /path/to/mvtec_anomaly_detection \
    --output_dir data/splits \
    --val_ratio 0.2 \
    --seed 42
```

---

## Usage

### Training

Train a model using a configuration file:

```bash
# Train SegFormer
python scripts/train.py --config configs/segformer.yaml

# Train HRNet+OCR
python scripts/train.py --config configs/hrnet_ocr.yaml
```

**Override configuration parameters**:

```bash
python scripts/train.py \
    --config configs/segformer.yaml \
    --batch_size 16 \
    --learning_rate 1e-4 \
    --epochs 100
```

**Resume training from checkpoint**:

```bash
python scripts/train.py \
    --config configs/segformer.yaml \
    --resume checkpoints/segformer_epoch_50.pth
```

### Evaluation

Evaluate a trained model:

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/segformer_best.pth \
    --config configs/segformer.yaml \
    --data_root /path/to/mvtec_anomaly_detection \
    --output_dir results/segformer
```

**Evaluate on specific categories**:

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/segformer_best.pth \
    --config configs/segformer.yaml \
    --categories bottle cable capsule
```

### Model Comparison

Compare multiple trained models:

```bash
python scripts/compare_models.py \
    --experiments results/hrnet_ocr results/segformer \
    --output_dir results/comparison \
    --metrics iou dice f1
```

**Generate comparison report**:

```bash
python scripts/compare_models.py \
    --experiments results/hrnet_ocr results/segformer \
    --output_dir results/comparison \
    --generate_report
```

---

## Configuration

Configuration files are in YAML format and located in `configs/`.

### Base Configuration (`configs/base_config.yaml`)

```yaml
# Data settings
data:
  root: /path/to/mvtec_anomaly_detection
  image_size: 512
  num_workers: 4

# Training settings
training:
  batch_size: 8
  epochs: 100
  optimizer: adamw
  learning_rate: 6e-5
  weight_decay: 0.01
  scheduler: cosine
  warmup_epochs: 5

# Augmentation
augmentation:
  horizontal_flip: true
  vertical_flip: true
  rotation: 15
  color_jitter: 0.2

# Evaluation
evaluation:
  metrics: [iou, dice, precision, recall, f1]
  threshold: 0.5
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `image_size` | Input image resolution | 512 |
| `batch_size` | Training batch size | 8 |
| `learning_rate` | Initial learning rate | 6e-5 |
| `epochs` | Number of training epochs | 100 |
| `optimizer` | Optimizer type (adam, adamw, sgd) | adamw |
| `scheduler` | LR scheduler (cosine, step, poly) | cosine |

---

## Model Architectures

### HRNet+OCR

**High-Resolution Network with Object-Contextual Representations**

HRNet maintains high-resolution representations throughout the network by connecting high-to-low resolution convolutions in parallel and repeatedly exchanging information across resolutions. OCR augments these representations with object region context.

**Key characteristics**:
- Maintains high-resolution features throughout
- Multi-scale feature fusion
- Object-contextual representation learning
- Strong performance on fine-grained segmentation

**Pretrained weights**: ImageNet-1K classification, Cityscapes/ADE20K segmentation

```yaml
# configs/hrnet_ocr.yaml
model:
  name: hrnet_ocr
  backbone: hrnet_w48
  pretrained: imagenet
  ocr:
    mid_channels: 512
    key_channels: 256
```

### SegFormer

**Simple and Efficient Design for Semantic Segmentation with Transformers**

SegFormer combines a hierarchical Transformer encoder (Mix Transformer) that outputs multi-scale features with a lightweight All-MLP decoder that aggregates information from different layers.

**Key characteristics**:
- Hierarchical Transformer encoder
- No positional encoding (better generalization)
- Lightweight MLP decoder
- Efficient and scalable

**Pretrained weights**: ImageNet-1K classification, ADE20K segmentation

```yaml
# configs/segformer.yaml
model:
  name: segformer
  encoder: mit_b2
  pretrained: ade20k
  decoder:
    embed_dim: 256
    num_classes: 2
```

### Pretrained Weights

| Model | Backbone | Pretrained | Source |
|-------|----------|------------|--------|
| HRNet+OCR | HRNet-W48 | ImageNet | [HRNet Repository](https://github.com/HRNet/HRNet-Semantic-Segmentation) |
| HRNet+OCR | HRNet-W48 | Cityscapes | [HRNet Repository](https://github.com/HRNet/HRNet-Semantic-Segmentation) |
| SegFormer | MiT-B0 to B5 | ImageNet | [SegFormer Repository](https://github.com/NVlabs/SegFormer) |
| SegFormer | MiT-B0 to B5 | ADE20K | [SegFormer Repository](https://github.com/NVlabs/SegFormer) |

---

## Results

### Overall Performance

*Results will be populated after experiments are completed.*

| Model | Backbone | mIoU | Dice | Precision | Recall | F1 | Params (M) | FLOPs (G) |
|-------|----------|------|------|-----------|--------|----|-----------:|----------:|
| HRNet+OCR | HRNet-W48 | - | - | - | - | - | 70.5 | 89.7 |
| SegFormer | MiT-B2 | - | - | - | - | - | 27.5 | 62.4 |

### Per-Category Results

*Results will be populated after experiments are completed.*

| Category | HRNet+OCR (IoU) | SegFormer (IoU) |
|----------|-----------------|-----------------|
| Bottle | - | - |
| Cable | - | - |
| Capsule | - | - |
| Carpet | - | - |
| Grid | - | - |
| Hazelnut | - | - |
| Leather | - | - |
| Metal Nut | - | - |
| Pill | - | - |
| Screw | - | - |
| Tile | - | - |
| Toothbrush | - | - |
| Transistor | - | - |
| Wood | - | - |
| Zipper | - | - |

---

## Citation

If you use this code in your research, please cite the original papers:

### HRNet

```bibtex
@inproceedings{SunXLW19,
  title={Deep High-Resolution Representation Learning for Visual Recognition},
  author={Ke Sun and Bin Xiao and Dong Liu and Jingdong Wang},
  booktitle={CVPR},
  year={2019}
}
```

### OCR

```bibtex
@inproceedings{YuanCW20,
  title={Object-Contextual Representations for Semantic Segmentation},
  author={Yuhui Yuan and Xilin Chen and Jingdong Wang},
  booktitle={ECCV},
  year={2020}
}
```

### SegFormer

```bibtex
@inproceedings{xie2021segformer,
  title={SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author={Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M and Luo, Ping},
  booktitle={NeurIPS},
  year={2021}
}
```

### MVTec AD

```bibtex
@inproceedings{bergmann2019mvtec,
  title={MVTec AD -- A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection},
  author={Bergmann, Paul and Fauser, Michael and Sattlegger, David and Steger, Carsten},
  booktitle={CVPR},
  year={2019}
}

@article{bergmann2021mvtec,
  title={The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection},
  author={Bergmann, Paul and Batzner, Kilian and Fauser, Michael and Sattlegger, David and Steger, Carsten},
  journal={International Journal of Computer Vision},
  year={2021}
}
```

---

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)**, matching the MVTec AD dataset license.

You are free to:
- **Share**: Copy and redistribute the material in any medium or format
- **Adapt**: Remix, transform, and build upon the material

Under the following terms:
- **Attribution**: You must give appropriate credit
- **NonCommercial**: You may not use the material for commercial purposes
- **ShareAlike**: If you remix, transform, or build upon the material, you must distribute your contributions under the same license

See [LICENSE](LICENSE) for more details.

---

## Acknowledgments

This work builds upon the following excellent open-source projects:

- [HRNet-Semantic-Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation) - Official HRNet implementation
- [SegFormer](https://github.com/NVlabs/SegFormer) - Official SegFormer implementation
- [mmsegmentation](https://github.com/open-mmlab/mmsegmentation) - OpenMMLab Semantic Segmentation Toolbox
- [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) - MVTec Anomaly Detection dataset

Special thanks to the authors of the original papers for their groundbreaking contributions to semantic segmentation research.

---

**Note**: This is a thesis project for academic purposes. For questions or issues, please open a GitHub issue or contact the author.
