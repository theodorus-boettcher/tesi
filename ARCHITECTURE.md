# Repository Architecture Guide

## 1. Project Overview

### 1.1 Thesis Goal

This repository implements the experimental framework for a thesis comparing two fundamentally different paradigms in semantic segmentation:

- **CNN-based**: HRNet + OCR (Object-Contextual Representations)
- **Transformer-based**: SegFormer (Hierarchical Vision Transformer with MLP decoder)

The core **research question** is: *How do convolutional and transformer-based architectures compare on pixel-level binary defect segmentation when evaluated under identical conditions?*

### 1.2 Why This Comparison Matters

Semantic segmentation has seen a paradigm shift from pure convolutional approaches toward vision transformers. However, most published comparisons are confounded by differences in training pipelines, data augmentation, evaluation protocols, or dataset preprocessing. This thesis isolates the architectural variable by holding everything else constant:

- Same dataset (MVTec AD, repurposed for supervised segmentation)
- Same data splits (60/20/20, seeded and reproducible)
- Same augmentation pipeline (Albumentations-based)
- Same loss functions, same training loop, same evaluation metrics
- Same hardware, same random seeds

The only thing that changes between runs is the model architecture and its architecture-appropriate optimizer configuration (SGD for HRNet, AdamW for SegFormer -- following each model's original paper).

### 1.3 What Makes This Approach Fair

```
                    CONTROLLED VARIABLES
    +-----------------------------------------------+
    |  Dataset:        MVTec AD (binary defects)     |
    |  Splits:         60% train / 20% val / 20% test|
    |  Augmentation:   Identical pipeline            |
    |  Loss:           Cross-Entropy + Dice          |
    |  Epochs:         200 (with early stopping)     |
    |  Image size:     512 x 512                     |
    |  Batch size:     8                             |
    |  Mixed precision: Enabled (FP16)               |
    |  Random seed:    42                            |
    |  Evaluation:     IoU, Dice, F1, Precision, Recall|
    +-----------------------------------------------+

                    INDEPENDENT VARIABLE
    +-----------------------------------------------+
    |  Model A:  HRNet-W48 + OCR  (CNN)             |
    |  Model B:  SegFormer-B5     (Transformer)     |
    +-----------------------------------------------+
```

---

## 2. High-Level Architecture Diagram

```
+===========================================================================+
|                           REPOSITORY STRUCTURE                            |
+===========================================================================+
|                                                                           |
|   configs/                   Entry-point scripts         Generated at     |
|   +----------+               +----------------+         runtime (ignored) |
|   | base.yaml|               | scripts/       |         +-------------+  |
|   | hrnet.yaml|----+         |  train.py      |-------->| experiments/|  |
|   | segformer |    |         |  evaluate.py   |         |  checkpoints|  |
|   |   .yaml  |    |         |  compare.py    |         |  logs/      |  |
|   +----------+    |         +-------+--------+         |  results/   |  |
|                   |                 |                   +-------------+  |
|                   v                 v                                     |
|   +---------------------------------------------------------------+     |
|   |                    CORE MODULES                                |     |
|   |                                                                |     |
|   |  data/              models/           training/    evaluation/ |     |
|   |  +-----------+      +------------+    +---------+  +---------+|     |
|   |  |prepare_   |      |base.py     |    |trainer  |  |metrics  ||     |
|   |  | splits.py |      |            |    | .py     |  | .py     ||     |
|   |  |mvtec_     |      |hrnet_ocr/  |    |losses   |  |compare  ||     |
|   |  | dataset.py|      | hrnet.py   |    | .py     |  | .py     ||     |
|   |  |transforms |      | ocr.py     |    |logger   |  |visualize||     |
|   |  | .py       |      | model.py   |    | .py     |  | .py     ||     |
|   |  |download   |      |            |    +---------+  +---------+|     |
|   |  | .py       |      |segformer/  |                            |     |
|   |  +-----------+      | model.py   |                            |     |
|   |                     +------------+                            |     |
|   +---------------------------------------------------------------+     |
|                                                                           |
|   tests/                 pretrained/          notebooks/                  |
|   +-----------+          +----------+         +----------+               |
|   |conftest.py|          |hrnet/    |         |(exploratory              |
|   |test_data  |          |  w48.pth |         | analysis) |              |
|   |test_models|          +----------+         +----------+               |
|   +-----------+                                                          |
+===========================================================================+
```

---

## 3. End-to-End Data Flow

The following diagram traces a single experiment from raw dataset to final comparison report:

```
PHASE 1: DATA PREPARATION
==========================

  MVTec AD Dataset (raw)
  +-------------------------------------------+
  | bottle/test/broken_large/000.png          |   The MVTec AD "train/" folder
  | bottle/ground_truth/broken_large/000.png  |   contains ONLY defect-free
  | cable/test/cut/001.png                    |   images. For supervised
  | cable/ground_truth/cut/001.png            |   segmentation we need
  | ...15 categories, ~5000 defective images  |   defective images + masks,
  +-------------------------------------------+   so we use "test/" instead.
              |
              | python data/prepare_splits.py --data-root ./mvtec
              v
  Split JSON files (60/20/20, stratified by category + defect type)
  +-------------------------------------------+
  | splits/mvtec_train.json  (~3000 samples)  |
  | splits/mvtec_val.json    (~1000 samples)  |
  | splits/mvtec_test.json   (~1000 samples)  |
  | splits/mvtec_metadata.json                |
  +-------------------------------------------+


PHASE 2: TRAINING (repeated for each model)
============================================

  YAML Config                   Split JSON + Images
  (configs/hrnet_ocr.yaml)      (splits/mvtec_train.json)
         |                              |
         v                              v
  +------------------------------------------------------+
  | scripts/train.py                                      |
  |                                                       |
  |  1. Load & validate YAML config                       |
  |  2. Set random seeds (42) for reproducibility         |
  |  3. Build MVTecADDataset with Albumentations transforms|
  |  4. Construct model (HRNet+OCR or SegFormer)          |
  |  5. Create optimizer (SGD or AdamW)                   |
  |  6. Create LR scheduler (poly or cosine)              |
  |  7. Create loss function (CE + Dice combined)         |
  |  8. Instantiate Trainer                               |
  |  9. trainer.train() -- runs training loop             |
  +------------------------------------------------------+
              |
              v
  +------------------------------------------------------+
  | training/trainer.py -- Unified Training Loop          |
  |                                                       |
  |  For each epoch:                                      |
  |    - Forward pass (with AMP / mixed precision)        |
  |    - Loss computation (main + auxiliary for HRNet)     |
  |    - Backward pass with gradient accumulation         |
  |    - Optimizer step                                   |
  |    - Validation every eval_interval epochs            |
  |    - Log metrics to console + CSV + text file         |
  |    - Save checkpoint if best IoU improves             |
  |    - Early stopping if no improvement for N epochs    |
  |    - LR scheduler step                                |
  +------------------------------------------------------+
              |
              v
  experiments/{model_name}/
  +-------------------------------------------+
  | checkpoints/best_model.pth                |
  | checkpoints/final_model.pth               |
  | checkpoints/checkpoint_epoch_50.pth       |
  | training.log                              |
  | metrics.csv                               |
  | config.txt                                |
  | results.yaml                              |
  +-------------------------------------------+


PHASE 3: EVALUATION (repeated for each model)
==============================================

  Best checkpoint + Test split
         |
         v
  +------------------------------------------------------+
  | scripts/evaluate.py                                   |
  |                                                       |
  |  1. Load trained checkpoint                           |
  |  2. Build model, load weights                         |
  |  3. Run inference on test split (no augmentation)     |
  |  4. Compute metrics: IoU, Dice, F1, Prec, Recall     |
  |  5. Generate per-category breakdown                   |
  |  6. Save confusion matrix visualization               |
  |  7. Save prediction overlays (TP/FP/FN color-coded)   |
  |  8. Export JSON + CSV results                         |
  +------------------------------------------------------+
              |
              v
  experiments/{model_name}/evaluation/
  +-------------------------------------------+
  | evaluation_results.json                   |
  | per_class_metrics.csv                     |
  | confusion_matrix.png                      |
  | summary.txt                               |
  | visualizations/sample_0001.png            |
  +-------------------------------------------+


PHASE 4: COMPARISON
====================

  Results from both models
         |
         v
  +------------------------------------------------------+
  | scripts/compare_models.py                             |
  |                                                       |
  |  1. Load metrics from experiments/hrnet_ocr/          |
  |  2. Load metrics from experiments/segformer/          |
  |  3. Generate side-by-side CSV comparison              |
  |  4. Generate Markdown report with rankings            |
  |  5. Create bar charts, radar charts, heatmaps         |
  |  6. Run statistical significance tests (paired t-test)|
  |  7. Generate comprehensive HTML report                |
  +------------------------------------------------------+
              |
              v
  experiments/comparison/
  +-------------------------------------------+
  | comparison.csv                            |
  | comparison.md                             |
  | summary.html                              |
  | statistical_tests.json                    |
  | plots/metrics_comparison.png              |
  | plots/ranking_comparison.png              |
  | plots/radar_comparison.png                |
  +-------------------------------------------+
```

---

## 4. Directory-by-Directory Walkthrough

### 4.1 Root Files

| File | Purpose |
|------|---------|
| `README.md` | Main documentation: project overview, installation, usage, results |
| `GETTING_STARTED.md` | Quick-start guide: hardware requirements, step-by-step setup |
| `requirements.txt` | Python dependency list (PyTorch, Transformers, Albumentations, etc.) |
| `setup.py` | Package installation so `import models`, `import training` works |
| `LICENSE` | CC BY-NC-SA 4.0 -- matches MVTec AD dataset license terms |
| `pytest.ini` | Test runner configuration for `pytest` |
| `.gitignore` | Excludes `experiments/`, `pretrained/`, datasets, generated splits |

### 4.2 Ignored / Generated Directories

| Directory | Purpose |
|-----------|---------|
| `experiments/` | All training outputs: checkpoints, logs, metrics (created at runtime) |
| `pretrained/` | Downloaded backbone weights: HRNet ImageNet, SegFormer MiT (populated during setup) |
| `notebooks/` | Placeholder for exploratory Jupyter notebooks |

---

### 4.3 configs/ -- Experiment Configuration

**Why it exists:** Reproducibility requires that every hyperparameter is recorded in a declarative file rather than scattered across command-line arguments. YAML configs make experiments self-documenting and diffable.

**How it fits:** The training script (`scripts/train.py`) reads a single YAML file that fully specifies the experiment. Changing from HRNet to SegFormer requires only pointing to a different config file.

**Configuration inheritance:** Model-specific configs reference a `_base_: "base.yaml"` key that defines shared defaults. Model configs then override only what differs.

```
configs/
  base.yaml         <-- Shared defaults (dataset, augmentation, training loop)
  hrnet_ocr.yaml    <-- HRNet-specific (inherits base, overrides optimizer/model)
  segformer.yaml    <-- SegFormer-specific (inherits base, overrides optimizer/model)
```

**Key parameters and what they control:**

```yaml
# ---- base.yaml (annotated excerpt) ----

dataset:
  name: "cityscapes"          # Dataset identifier
  num_classes: 19             # Overridden to 2 for MVTec binary segmentation
  ignore_index: 255           # Pixels marked 255 are excluded from loss/metrics

preprocessing:
  mean: [0.485, 0.456, 0.406]  # ImageNet normalization -- critical for
  std:  [0.229, 0.224, 0.225]  # pretrained backbone transfer learning
  crop_size: [512, 1024]       # Input resolution (H x W)

augmentation:
  train:
    random_scale: [0.5, 2.0]   # Multi-scale training range
    horizontal_flip: true       # 50% probability
    color_jitter:               # Brightness/contrast/saturation/hue
      enabled: true
      brightness: 0.2

training:
  epochs: 200                   # Maximum epochs (early stopping may cut short)
  lr_scheduler:
    name: "poly"                # Polynomial decay -- standard in segmentation
    power: 0.9                  # Decay exponent
    warmup:
      enabled: true
      epochs: 5                 # Linear warmup from near-zero LR

loss:
  name: "cross_entropy"
  aux_weight: 0.4               # Weight for HRNet auxiliary head loss

seed: 42                        # Global random seed
deterministic: false            # Set true for bit-exact reproducibility (slower)
```

```yaml
# ---- hrnet_ocr.yaml (annotated excerpt) ----

_base_: "base.yaml"             # Inherit all base settings

model:
  name: "hrnet_ocr"
  backbone:
    name: "hrnetv2_w48"         # W48 variant: 48/96/192/384 channel branches
    pretrained: true            # Load ImageNet-pretrained backbone

optimizer:
  name: "sgd"                   # SGD + momentum is standard for HRNet
  lr: 0.01                      # Higher LR than transformers
  momentum: 0.9
  weight_decay: 0.0005
```

```yaml
# ---- segformer.yaml (annotated excerpt) ----

_base_: "base.yaml"

model:
  name: "segformer"
  backbone:
    name: "mit_b5"              # Mix Transformer B5 (largest variant)
    drop_path_rate: 0.1         # Stochastic depth for regularization

optimizer:
  name: "adamw"                 # AdamW is standard for transformer training
  lr: 0.00006                   # Much lower LR than CNNs
  weight_decay: 0.01
  layer_decay:
    enabled: true               # Lower LR for earlier (pretrained) layers
    decay_rate: 0.9             # Each layer gets 0.9x the LR of the layer above
```

---

### 4.4 data/ -- Dataset Handling and Preprocessing

**Why it exists:** The MVTec Anomaly Detection dataset was designed for *unsupervised anomaly detection*, not supervised segmentation. Its `train/` folder contains only defect-free ("good") images with no masks. To train a supervised segmentation model, we must repurpose the `test/` folder -- which contains both defective images and pixel-level ground-truth masks -- as our entire labeled dataset. This module handles that non-trivial conversion.

**How it fits in the bigger picture:**

```
MVTec AD (original purpose: anomaly detection)
+-----------------------------------------------+
|  train/good/     <-- defect-free, no masks    |  NOT USED for supervised
|                       (useless for our task)  |  segmentation training
+-----------------------------------------------+
|  test/broken_*/  <-- defective + masks        |  THIS is our labeled data
|  test/good/      <-- defect-free test samples |
+-----------------------------------------------+

Our supervised segmentation setup:
+-----------------------------------------------+
|  From test/:                                  |
|    60% --> training split (with augmentation)  |
|    20% --> validation split (no augmentation)  |
|    20% --> test split (no augmentation)        |
+-----------------------------------------------+
```

#### File-by-file breakdown:

**`data/prepare_splits.py`** -- Dataset Splitting Strategy

This script walks the MVTec AD directory tree across all 15 object categories (bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper), collects every defective image with its corresponding ground-truth mask, and splits them into train/val/test JSON files.

Key design decisions:
- **Stratified splitting**: Samples are grouped by `(category, defect_type)` before splitting, so each split has a proportional representation of every defect type in every category. This prevents the test set from missing entire defect classes.
- **Good sample inclusion**: A configurable ratio (default 20%) of defect-free samples is included to prevent the model from predicting "defect everywhere."
- **Deterministic**: Uses `random.seed(42)` so the exact same splits are generated every time.

```bash
# Example usage:
python data/prepare_splits.py \
    --data-root ./mvtec_anomaly_detection \
    --output-dir ./splits \
    --train-ratio 0.6 \
    --val-ratio 0.2 \
    --test-ratio 0.2 \
    --seed 42

# Output:
#   splits/mvtec_train.json  (list of {image, mask, category, defect_type})
#   splits/mvtec_val.json
#   splits/mvtec_test.json
#   splits/mvtec_metadata.json
```

**`data/mvtec_dataset.py`** -- PyTorch Dataset

A standard PyTorch `Dataset` that reads the split JSON, loads images as RGB numpy arrays, loads masks as binary arrays, and returns `{pixel_values, labels, metadata}` dictionaries. Key implementation details:

- **Binary mask creation**: MVTec masks are grayscale (0-255). The dataset thresholds at 127: `mask = (mask > 127).astype(uint8)`. This converts to clean 0/1 binary masks for the segmentation task.
- **Good sample handling**: For defect-free samples (no mask file), a zero-filled mask of matching dimensions is created.
- **ImageNet normalization**: Applied by default (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) because both models use ImageNet-pretrained backbones.
- **Flexible transforms**: Accepts an Albumentations transform that operates on both image and mask simultaneously, ensuring geometric transforms are applied consistently.

**`data/transforms.py`** -- Augmentation Pipeline

Uses the Albumentations library for augmentations that are applied jointly to image and mask (so a rotation applied to the image is identically applied to the mask):

```
Training augmentation pipeline:
  1. Resize to 512x512
  2. HorizontalFlip (p=0.5)
  3. VerticalFlip (p=0.5)
  4. RandomRotate90 (p=0.5)
  5. ShiftScaleRotate (shift=0.1, scale=0.2, rotate=45deg, p=0.5)
  6. ColorJitter (brightness/contrast/saturation/hue, p=0.5)
  7. GaussNoise (variance 10-50, p=0.3)
  8. Normalize (ImageNet stats)
  9. ToTensorV2

Validation/Test pipeline (no augmentation):
  1. Resize to 512x512
  2. Normalize (ImageNet stats)
  3. ToTensorV2
```

Augmentation rationale:
- **Geometric transforms** (flip, rotate, shift-scale) simulate the fact that defects can appear at any orientation or position on the object.
- **Color jitter** simulates lighting variation in industrial inspection settings.
- **Gaussian noise** improves robustness to sensor noise.
- **No random cropping** (unlike Cityscapes training) because MVTec images are relatively small and defects can be tiny -- cropping risks cutting them out entirely.

**`data/download.py`** -- Download instructions and dataset verification utilities.

---

### 4.5 models/ -- Model Implementations

**Why it exists:** The thesis compares two fundamentally different architectures. To make this comparison scientifically valid, both models must expose an identical interface so that the training loop, evaluation code, and comparison tools work without any model-specific branching.

**How it fits:** The abstract base class `BaseSegmentationModel` defines the contract. Both `HRNetOCRWrapper` and `SegFormerWrapper` implement it. The training loop in `trainer.py` only ever calls `model(pixel_values, labels)`, `model.get_predictions(logits, target_size)`, and `model.name` -- it never needs to know which architecture is running.

```
models/
  base.py                 <-- Abstract interface (the contract)
  hrnet_ocr/
    hrnet.py              <-- HRNet backbone (multi-resolution CNN)
    ocr.py                <-- OCR head (object-contextual attention)
    model.py              <-- HRNetOCRWrapper (implements BaseSegmentationModel)
  segformer/
    model.py              <-- SegFormerWrapper (implements BaseSegmentationModel)
```

#### 4.5.1 The Unified Interface (`models/base.py`)

```python
class BaseSegmentationModel(ABC, nn.Module):
    """Every segmentation model must implement these four methods."""

    @abstractmethod
    def forward(self, pixel_values, labels=None) -> Dict[str, Tensor]:
        """Returns {"logits": ..., "loss": ...}"""

    @abstractmethod
    def get_predictions(self, logits, target_size) -> Tensor:
        """Upsample logits and argmax to get pixel-level class predictions"""

    @abstractmethod
    def load_pretrained_weights(self, weights_path=None) -> None:
        """Load pretrained backbone weights"""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name for logging"""
```

This interface is crucial for fair comparison because:
1. `forward()` returns a dictionary with `"logits"` and optional `"loss"`, so the trainer handles both models identically.
2. `get_predictions()` encapsulates the upsampling strategy (bilinear with `align_corners=True` for HRNet, `align_corners=False` for SegFormer -- following each model's original implementation).
3. The trainer never contains `if model_type == "hrnet": ... elif model_type == "segformer": ...` branching.

#### 4.5.2 HRNet + OCR Architecture

HRNet (High-Resolution Network) maintains **parallel branches at multiple resolutions** throughout the entire forward pass, exchanging information between them via multi-scale fusion modules. This is fundamentally different from encoder-decoder architectures that downsample then upsample.

```
HRNet-W48 Architecture:

Input (3, 512, 512)
      |
  [Stem: 2x Conv3x3, stride=2]  -->  (64, 128, 128)
      |
  [Stage 1: 4 Bottleneck blocks]  -->  (256, 128, 128)
      |
  [Stage 2: 1 module, 2 parallel branches]
      |--- Branch 1: (48,  128, 128)  -- 1/4 resolution
      |--- Branch 2: (96,   64,  64)  -- 1/8 resolution
      |         \---- Multi-scale fusion ----/
      |
  [Stage 3: 4 modules, 3 parallel branches]
      |--- Branch 1: (48,  128, 128)  -- 1/4 resolution
      |--- Branch 2: (96,   64,  64)  -- 1/8 resolution
      |--- Branch 3: (192,  32,  32)  -- 1/16 resolution
      |         \---- Multi-scale fusion (repeated 4x) ----/
      |
  [Stage 4: 3 modules, 4 parallel branches]
      |--- Branch 1: (48,  128, 128)  -- 1/4 resolution
      |--- Branch 2: (96,   64,  64)  -- 1/8 resolution
      |--- Branch 3: (192,  32,  32)  -- 1/16 resolution
      |--- Branch 4: (384,  16,  16)  -- 1/32 resolution
      |         \---- Multi-scale fusion (repeated 3x) ----/
      |
  [Feature Aggregation]
      |--- Upsample all branches to 1/4 resolution
      |--- Concatenate: 48 + 96 + 192 + 384 = 720 channels
      v
  (720, 128, 128)
      |
  [OCR Head]
      |--- Aux head: Conv(720 -> 2) for coarse segmentation
      |--- Spatial Gather: create object region representations
      |--- Object Attention: pixel-to-region scaled dot-product attention
      |--- Spatial OCR: concatenate context + features, refine with Conv
      |--- Final head: Conv(512 -> 2) for final segmentation
      v
  Main output:  (2, 128, 128)  -- 1/4 resolution logits
  Aux output:   (2, 128, 128)  -- auxiliary loss for deep supervision
```

The OCR (Object-Contextual Representations) head is particularly noteworthy:
1. A coarse auxiliary segmentation is computed first.
2. This coarse segmentation is used as soft attention weights to create "object region" representations (class-specific feature averages).
3. Each pixel then attends to these region representations via scaled dot-product attention, gaining contextual information about which object class it likely belongs to.
4. The context is concatenated with the original features and refined through a final convolution.

This two-stage process (coarse segmentation -> object context -> refined segmentation) is why HRNet+OCR has an auxiliary loss with weight 0.4 -- it supervises the coarse segmentation that feeds the OCR module.

#### 4.5.3 SegFormer Architecture

SegFormer combines a hierarchical Vision Transformer encoder (Mix Transformer / MiT) with a lightweight all-MLP decoder. Its key innovation is avoiding positional encodings, making it more robust to resolution changes.

```
SegFormer-B5 Architecture:

Input (3, 512, 512)
      |
  [Mix Transformer Encoder - 4 Hierarchical Stages]
      |
  Stage 1: Patch embed (4x4, stride 4) + 3 Transformer blocks
      |--- Efficient Self-Attention (sr_ratio=8, reducing K/V spatial dims)
      |--- Mix-FFN (Conv3x3 inside FFN instead of positional encoding)
      |--- Output: (64, 128, 128)   -- 1/4 resolution
      |
  Stage 2: Patch embed (2x2, stride 2) + 6 Transformer blocks
      |--- Efficient Self-Attention (sr_ratio=4)
      |--- Mix-FFN
      |--- Output: (128, 64, 64)    -- 1/8 resolution
      |
  Stage 3: Patch embed (2x2, stride 2) + 40 Transformer blocks
      |--- Efficient Self-Attention (sr_ratio=2)
      |--- Mix-FFN
      |--- Output: (320, 32, 32)    -- 1/16 resolution
      |
  Stage 4: Patch embed (2x2, stride 2) + 3 Transformer blocks
      |--- Efficient Self-Attention (sr_ratio=1, full attention)
      |--- Mix-FFN
      |--- Output: (512, 16, 16)    -- 1/32 resolution
      |
  [Lightweight MLP Decoder]
      |--- Project each stage output to 768-dim via MLP
      |--- Upsample all to 1/4 resolution (128x128)
      |--- Concatenate: 768 * 4 = 3072 channels
      |--- Fuse with MLP: 3072 -> 768
      |--- Classify: 768 -> 2 (num_classes)
      v
  Output: (2, 128, 128)  -- 1/4 resolution logits
```

Key differences from HRNet:
- **No auxiliary loss**: SegFormer does not use deep supervision. `aux_weight: 0.0` in the config.
- **No positional encoding**: Mix-FFN uses a 3x3 depthwise convolution inside the feed-forward network to inject position information implicitly.
- **Efficient self-attention**: Spatial reduction ratios (8, 4, 2, 1) reduce the computational cost of attention from O(N^2) to approximately O(N^2/R^2).
- **Pretrained weights from Hugging Face Hub**: Loaded directly via `SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b5")`.

#### 4.5.4 Architecture Comparison Table

```
+---------------------+----------------------------+----------------------------+
|                     | HRNet-W48 + OCR            | SegFormer-B5               |
+---------------------+----------------------------+----------------------------+
| Paradigm            | CNN (multi-resolution)     | Transformer (hierarchical) |
| Backbone            | 4 parallel branches with   | 4 sequential stages with   |
|                     | repeated multi-scale fusion| efficient self-attention    |
| Head                | OCR (object-contextual     | MLP decoder (lightweight   |
|                     | attention + aux head)      | feature fusion)            |
| Output resolution   | 1/4 of input               | 1/4 of input               |
| Auxiliary loss      | Yes (weight=0.4)           | No                         |
| Optimizer           | SGD (lr=0.01, mom=0.9)     | AdamW (lr=6e-5, wd=0.01)  |
| LR Schedule         | Poly (power=0.9)           | Poly (power=1.0, linear)  |
| Layer-wise LR decay | No                         | Yes (decay_rate=0.9)       |
| Pretrained weights  | Local .pth files (ImageNet)| Hugging Face Hub (ImageNet)|
| Key innovation      | Never loses spatial info   | No positional encoding     |
|                     | via parallel hi-res branch | needed (Mix-FFN provides)  |
+---------------------+----------------------------+----------------------------+
```

#### 4.5.5 Pretrained Weights Strategy

Both models use ImageNet-pretrained backbones. Only the segmentation head is randomly initialized and trained from scratch. This transfer learning approach is critical because:
1. MVTec AD is relatively small (~5000 defective images across all categories).
2. ImageNet features (edges, textures, shapes) transfer well to defect detection.
3. The backbone features are fine-tuned (not frozen) during training.

For HRNet, pretrained weights are stored locally:
```
pretrained/hrnet/hrnet_w48_imagenet_pretrained.pth
```

For SegFormer, pretrained weights are downloaded automatically from Hugging Face:
```python
SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/mit-b5",
    num_labels=2,
    ignore_mismatched_sizes=True  # Head has different num_classes
)
```

---

### 4.6 training/ -- Training Infrastructure

**Why it exists:** A unified training loop eliminates implementation differences as a confounding variable. Both models are trained with the exact same training logic: same gradient accumulation, same mixed-precision setup, same checkpointing strategy, same early stopping criterion.

**How it fits:** `scripts/train.py` instantiates the `Trainer` class with a model, dataloaders, optimizer, scheduler, and loss function. The `Trainer` handles the entire training lifecycle.

```
training/
  trainer.py    <-- Unified training loop (the core engine)
  losses.py     <-- Loss function implementations and factory
  logger.py     <-- File-based logging (console + text + CSV)
```

#### 4.6.1 Training Loop Components (`training/trainer.py`)

The `Trainer` class orchestrates the following per-epoch workflow:

```
For each epoch (1 to max_epochs):
  +----------------------------------------------------------+
  | _train_epoch():                                          |
  |   model.train()                                          |
  |   for batch in train_loader:                             |
  |     with autocast():              # Mixed precision (FP16)|
  |       outputs = model(images, labels)                    |
  |       loss = outputs["loss"] / accum_steps               |
  |     scaler.scale(loss).backward()                        |
  |     if step % accum_steps == 0:                          |
  |       scaler.step(optimizer)                             |
  |       scaler.update()                                    |
  |       optimizer.zero_grad()                              |
  +----------------------------------------------------------+
              |
  +----------------------------------------------------------+
  | _validate() (every eval_interval epochs):                |
  |   model.eval()                                           |
  |   with torch.no_grad():                                  |
  |     for batch in val_loader:                             |
  |       outputs = model(images, labels)                    |
  |       predictions = model.get_predictions(logits, size)  |
  |       accumulate predictions and labels                  |
  |   metrics = compute_metrics(all_preds, all_labels)       |
  +----------------------------------------------------------+
              |
  +----------------------------------------------------------+
  | Decision logic:                                          |
  |   if val_iou > best_iou:                                 |
  |     save "best_model.pth"                                |
  |     reset patience counter                               |
  |   else:                                                  |
  |     patience_counter += 1                                |
  |     if patience_counter >= 20:                           |
  |       EARLY STOP                                         |
  |                                                          |
  |   if epoch % save_interval == 0:                         |
  |     save "checkpoint_epoch_{N}.pth"                      |
  |                                                          |
  |   scheduler.step()                                       |
  +----------------------------------------------------------+
```

**Key implementation details:**
- **Mixed precision (AMP)**: `torch.cuda.amp.autocast()` and `GradScaler` are used to train in FP16 where safe, reducing memory by ~40% and improving throughput.
- **Gradient accumulation**: If `gradient_accumulation_steps > 1`, gradients are accumulated over multiple forward passes before a single optimizer step, effectively simulating a larger batch size.
- **Checkpoint contents**: Each `.pth` file stores the model state dict, optimizer state dict, scheduler state dict, scaler state dict, and training state (epoch, best_metric, etc.), enabling seamless training resumption.

#### 4.6.2 Loss Functions (`training/losses.py`)

**Why multiple loss functions:** Binary defect segmentation suffers from severe class imbalance -- defect pixels are often less than 5% of the image. Standard cross-entropy is dominated by the overwhelming background class. Combining region-based losses (Dice) with pixel-wise losses (CE) addresses this.

Available losses:

| Loss | Purpose | Formula |
|------|---------|---------|
| `CrossEntropyWithIgnore` | Pixel-wise classification | `-log(p_c)` per pixel |
| `DiceLoss` | Region overlap optimization | `1 - 2|X AND Y| / (|X| + |Y|)` |
| `FocalLoss` | Hard example mining | `-alpha * (1-p_t)^gamma * log(p_t)` |
| `CombinedLoss` | Weighted sum of multiple losses | `w1*L1 + w2*L2` |

The default configuration uses `CombinedLoss([CrossEntropy, Dice], weights=[1.0, 0.5])`:
- Cross-entropy provides stable per-pixel gradients.
- Dice loss directly optimizes the IoU-like metric we care about.
- The 0.5 weight for Dice prevents it from dominating early training when predictions are poor.

Additionally, HRNet+OCR computes its own internal loss in `forward()`:
```python
total_loss = 1.0 * main_CE_loss + 0.4 * auxiliary_CE_loss
```
This auxiliary loss supervises the coarse segmentation that feeds the OCR attention module.

Factory function for configuration-driven loss creation:
```python
loss_fn = get_loss_function({
    "type": "combined",
    "losses": [
        {"type": "cross_entropy", "weight": 1.0},
        {"type": "dice", "weight": 0.5}
    ]
})
```

#### 4.6.3 Logging Strategy (`training/logger.py`)

**Why file-based logging:** External services (Weights & Biases, TensorBoard) add dependencies and require internet access. Simple file-based logging produces results that are:
- Immediately inspectable with any text editor or spreadsheet tool
- Fully self-contained (no external service needed to view results)
- Easy to version-control alongside the code

Three output channels:

1. **Console output** -- Real-time progress with `tqdm` bars and per-epoch summaries.
2. **Text log file** (`training.log`) -- Timestamped log entries with full configuration dump at the start.
3. **CSV metrics file** (`metrics.csv`) -- Structured tabular data for automated analysis:
   ```csv
   epoch,train_loss,val_loss,val_iou,val_dice,val_precision,val_recall,val_f1
   1,0.8934,0.7123,0.1234,0.2198,0.1500,0.9800,0.2601
   2,0.6521,0.5890,0.2345,0.3800,0.2800,0.9500,0.4327
   ...
   ```

A separate `config.txt` file is saved with the full configuration dictionary for exact experiment reproduction.

---

### 4.7 evaluation/ -- Evaluation and Comparison Tools

**Why it exists:** The thesis contribution is a *comparison*, not just training two models. The evaluation module provides standardized metrics computation, per-category breakdowns, statistical significance testing, and visual inspection tools.

```
evaluation/
  metrics.py     <-- Binary segmentation metrics (IoU, Dice, F1, etc.)
  compare.py     <-- Cross-model comparison reports and charts
  visualize.py   <-- Prediction overlay visualizations and HTML reports
```

#### 4.7.1 Metrics (`evaluation/metrics.py`)

**Why these specific metrics:**

| Metric | Why it matters for defect detection |
|--------|-------------------------------------|
| **IoU (Defect)** | Primary metric. Measures overlap between predicted and true defect regions. Penalizes both false positives and false negatives. Standard in segmentation benchmarks. |
| **Dice** | Equivalent to F1 at the pixel level. More forgiving than IoU for small defects (Dice >= IoU always). Commonly used in medical imaging where defect-like anomaly detection is standard. |
| **Precision** | "Of all pixels I predicted as defect, how many truly are?" High precision means few false alarms -- critical in manufacturing where false positives waste inspection time. |
| **Recall** | "Of all true defect pixels, how many did I find?" High recall means few missed defects -- critical for quality assurance. |
| **F1** | Harmonic mean of precision and recall. Balances the two. |
| **Pixel Accuracy** | Overall percentage correct. Reported for completeness but misleading for imbalanced data (a "predict all background" model gets >95% accuracy). |

The `ConfusionMatrix` class accumulates TP/FP/TN/FN counts across batches for memory-efficient computation over the full test set.

The `compute_metrics_per_category()` function breaks down results by MVTec category, which is essential because:
- Some categories (e.g., carpet, leather) have texture defects -- potentially easier for CNNs.
- Some categories (e.g., transistor, cable) have structural defects -- potentially easier for Transformers with global context.
- Per-category analysis reveals where each architecture excels or struggles.

#### 4.7.2 Model Comparison (`evaluation/compare.py`)

The `ModelComparator` class is the backbone of the comparison analysis:

```python
comparator = ModelComparator()
comparator.add_model("HRNet-W48-OCR", hrnet_metrics, hrnet_category_metrics)
comparator.add_model("SegFormer-B5", segformer_metrics, segformer_category_metrics)

# Generate everything
outputs = comparator.generate_report(
    output_dir="experiments/comparison",
    include_plots=True,
    include_category_breakdown=True
)
```

Generated outputs:
- **CSV comparison table** with rankings per metric
- **Markdown report** with best model summary
- **Bar charts** for each metric
- **Combined grouped bar chart** comparing all metrics
- **Radar/spider chart** for multi-metric profile comparison
- **Category heatmap** showing per-category performance across models
- **Statistical significance** via paired t-test, Wilcoxon signed-rank, or Mann-Whitney U test (using per-category results as paired samples)

#### 4.7.3 Visualization (`evaluation/visualize.py`)

Prediction visualizations use a **TP/FP/FN color coding** scheme:

```
Green = True Positive  (correctly detected defect)
Red   = False Positive (incorrectly flagged as defect)
Blue  = False Negative (missed defect)
```

Each visualization shows 4 panels: Original Image | Ground Truth | Prediction | Overlay.

The `VisualizationManager` class handles batch visualization and generates a **self-contained HTML report** with:
- Embedded base64 images (no external file dependencies)
- Metrics dashboard with color-coded cards
- Interactive-style layout with CSS grid
- Legend for color coding

---

### 4.8 scripts/ -- Entry-Point Scripts

**Why it exists:** Scripts are the user-facing entry points. They parse command-line arguments, wire together the core modules, and orchestrate the complete workflow.

```
scripts/
  train.py          <-- Train a single model
  evaluate.py       <-- Evaluate a trained model
  compare_models.py <-- Compare multiple experiments
```

#### 4.8.1 Complete Workflow from Start to Finish

```bash
# ==============================================================
# STEP 0: Setup (one-time)
# ==============================================================
pip install -e .                     # Install package in development mode
pip install -r requirements.txt      # Install dependencies

# Download MVTec AD dataset (manual, ~4.9 GB)
# Place at: ./data/mvtec_anomaly_detection/

# Download pretrained HRNet weights (manual)
# Place at: ./pretrained/hrnet/hrnet_w48_imagenet_pretrained.pth
# SegFormer weights are downloaded automatically from Hugging Face.


# ==============================================================
# STEP 1: Prepare data splits
# ==============================================================
python data/prepare_splits.py \
    --data-root ./data/mvtec_anomaly_detection \
    --output-dir ./splits \
    --seed 42

# Creates:
#   splits/mvtec_train.json   (~60% of defective samples)
#   splits/mvtec_val.json     (~20%)
#   splits/mvtec_test.json    (~20%)
#   splits/mvtec_metadata.json


# ==============================================================
# STEP 2: Train HRNet+OCR
# ==============================================================
python scripts/train.py \
    --config configs/hrnet_ocr.yaml \
    --seed 42

# Creates:
#   experiments/hrnet_ocr/checkpoints/best_model.pth
#   experiments/hrnet_ocr/checkpoints/final_model.pth
#   experiments/hrnet_ocr/training.log
#   experiments/hrnet_ocr/metrics.csv
#   experiments/hrnet_ocr/results.yaml


# ==============================================================
# STEP 3: Train SegFormer
# ==============================================================
python scripts/train.py \
    --config configs/segformer.yaml \
    --seed 42

# Creates:
#   experiments/segformer/checkpoints/best_model.pth
#   experiments/segformer/checkpoints/final_model.pth
#   experiments/segformer/training.log
#   experiments/segformer/metrics.csv
#   experiments/segformer/results.yaml


# ==============================================================
# STEP 4: Evaluate both models on test set
# ==============================================================
python scripts/evaluate.py \
    --checkpoint experiments/hrnet_ocr/checkpoints/best_model.pth \
    --split test \
    --save-predictions

python scripts/evaluate.py \
    --checkpoint experiments/segformer/checkpoints/best_model.pth \
    --split test \
    --save-predictions

# Creates (for each model):
#   experiments/{model}/evaluation/test/evaluation_results.json
#   experiments/{model}/evaluation/test/per_class_metrics.csv
#   experiments/{model}/evaluation/test/confusion_matrix.png
#   experiments/{model}/evaluation/test/summary.txt
#   experiments/{model}/evaluation/test/visualizations/*.png


# ==============================================================
# STEP 5: Compare models
# ==============================================================
python scripts/compare_models.py \
    --experiments experiments/hrnet_ocr experiments/segformer \
    --metric iou_defect \
    --output-dir experiments/comparison

# Creates:
#   experiments/comparison/comparison.csv
#   experiments/comparison/comparison.md
#   experiments/comparison/summary.html
#   experiments/comparison/statistical_tests.json
#   experiments/comparison/plots/metrics_comparison.png
#   experiments/comparison/plots/ranking_comparison.png
#   experiments/comparison/plots/radar_comparison.png


# ==============================================================
# STEP 6: Run tests (optional, for development)
# ==============================================================
pytest tests/ -v
```

#### 4.8.2 What Outputs to Expect

After a complete run, the `experiments/` directory looks like:

```
experiments/
  hrnet_ocr/
    checkpoints/
      best_model.pth              (~400 MB, contains full training state)
      final_model.pth
      checkpoint_epoch_50.pth
      checkpoint_epoch_100.pth
    training.log                  (timestamped training progress)
    metrics.csv                   (epoch-by-epoch val metrics)
    config.txt                    (experiment configuration snapshot)
    results.yaml                  (final summary: best IoU, training time, etc.)
    evaluation/
      test/
        evaluation_results.json   (all metrics in structured JSON)
        per_class_metrics.csv     (per-class IoU, Dice, F1, etc.)
        confusion_matrix.png      (2x2 confusion matrix visualization)
        summary.txt               (human-readable metrics summary)
        visualizations/
          sample_0001.png         (image | GT | pred | overlay)
          sample_0002.png
          ...

  segformer/
    (identical structure)

  comparison/
    comparison.csv                (side-by-side metrics table)
    comparison.md                 (Markdown report with rankings)
    summary.html                  (interactive HTML comparison report)
    statistical_tests.json        (p-values, effect sizes)
    per_category_comparison.csv   (per-category breakdown)
    plots/
      metrics_comparison.png      (grouped bar chart)
      ranking_comparison.png      (horizontal bar chart)
      radar_comparison.png        (spider/radar chart)
      metric_distribution.png     (box plot)
```

---

### 4.9 tests/ -- Unit Tests

```
tests/
  conftest.py       <-- Shared pytest fixtures (synthetic images, dummy configs)
  test_dataset.py   <-- Tests for data loading, augmentation, split correctness
  test_models.py    <-- Tests for model forward passes, output shapes, interface
```

Tests verify:
- Both models produce output shape `[B, 2, H/4, W/4]` for input `[B, 3, H, W]`.
- Both models implement all abstract methods from `BaseSegmentationModel`.
- The dataset correctly loads images and creates binary masks.
- Augmentation pipelines produce valid outputs (correct shapes, value ranges).

Run tests with: `pytest tests/ -v`

---

## 5. Model Comparison Strategy

### 5.1 How Fair Comparison Is Ensured

The comparison is designed to be as fair as possible while respecting each architecture's best practices:

| Aspect | Same or Different? | Rationale |
|--------|-------------------|-----------|
| Dataset | Same | Required for comparison |
| Data splits | Same | Same seed, same JSON files |
| Image resolution | Same (512x512) | Same computational budget |
| Augmentation | Same | Eliminate augmentation as a variable |
| Number of epochs | Same (200 max) | Same training budget |
| Early stopping | Same (patience=20) | Same convergence criterion |
| Mixed precision | Same (FP16) | Same numerical precision |
| Batch size | Same (8) | Same effective gradient noise |
| Evaluation metrics | Same | Same scoring rubric |
| Evaluation protocol | Same | Same test set, same code path |
| Random seeds | Same (42) | Same initialization and data ordering |
| Optimizer | **Different** | SGD for HRNet, AdamW for SegFormer -- following each model's original paper. Using the same optimizer would disadvantage one architecture. |
| Learning rate | **Different** | 0.01 for SGD, 6e-5 for AdamW -- standard practice. These are not comparable numbers due to different optimizer dynamics. |
| LR schedule | **Different** | Poly(0.9) for HRNet, Poly(1.0) for SegFormer -- following original papers. |
| Auxiliary loss | **Different** | HRNet+OCR uses aux loss (weight=0.4), SegFormer does not -- this is an architectural feature, not a training choice. |

### 5.2 Why Optimizer Differences Are Acceptable

Using SGD for both models or AdamW for both models would *not* be a fairer comparison. Each architecture was designed and validated with a specific optimizer:
- HRNet papers consistently use SGD with momentum. Using AdamW would underperform.
- SegFormer and other transformer architectures rely on AdamW. Using SGD would underperform.

The thesis compares the *complete system* (architecture + its recommended training recipe), which is the practically relevant comparison: "If I choose HRNet vs. SegFormer for my defect detection task, which gives better results following best practices?"

---

## 6. Reproducibility

### 6.1 Random Seed Control

```python
# From scripts/train.py
def set_random_seeds(seed: int):
    random.seed(seed)              # Python stdlib
    np.random.seed(seed)           # NumPy
    torch.manual_seed(seed)        # PyTorch CPU
    torch.cuda.manual_seed(seed)   # PyTorch single GPU
    torch.cuda.manual_seed_all(seed)  # PyTorch all GPUs
    torch.backends.cudnn.deterministic = True   # Deterministic cuDNN
    torch.backends.cudnn.benchmark = False      # Disable auto-tuner
```

The seed `42` is used consistently for:
- Data splitting (`prepare_splits.py --seed 42`)
- Training initialization and data shuffling (`train.py --seed 42`)

### 6.2 Deterministic Training

Setting `torch.backends.cudnn.deterministic = True` forces cuDNN to use deterministic algorithms for convolutions. Combined with `benchmark = False`, this ensures bit-exact reproducibility at the cost of some training speed (typically 10-20% slower).

### 6.3 What Is Logged

Every experiment saves:
- The exact configuration used (`config.txt`)
- Per-epoch metrics (`metrics.csv`) for post-hoc learning curve analysis
- The full training log (`training.log`) with timestamps
- The best and final model checkpoints (including optimizer state for resumption)
- A YAML summary (`results.yaml`) with the final best metric, epoch, and training time

---

## 7. Extensibility

### 7.1 Adding a New Model

To add a third architecture (e.g., DeepLabV3+):

1. **Create a new model directory:**
   ```
   models/deeplabv3/
     __init__.py
     model.py
   ```

2. **Implement `BaseSegmentationModel`:**
   ```python
   class DeepLabV3Wrapper(BaseSegmentationModel):
       def forward(self, pixel_values, labels=None) -> Dict[str, Tensor]:
           ...  # Must return {"logits": ..., "loss": ...}

       def get_predictions(self, logits, target_size) -> Tensor:
           ...  # Upsample + argmax

       def load_pretrained_weights(self, weights_path=None) -> None:
           ...

       @property
       def name(self) -> str:
           return "DeepLabV3-ResNet101"
   ```

3. **Register it in `scripts/train.py`:**
   ```python
   elif model_type == "deeplabv3":
       model = DeepLabV3Wrapper(...)
   ```

4. **Create a config file:**
   ```yaml
   # configs/deeplabv3.yaml
   _base_: "base.yaml"
   model:
     name: "deeplabv3"
     backbone: "resnet101"
     ...
   ```

5. **Train, evaluate, and compare** -- all existing tools work automatically because the new model implements the same interface.

### 7.2 Adding a New Dataset

To switch from MVTec AD to another dataset:

1. Create a new dataset class that returns `{"pixel_values": tensor, "labels": tensor}`.
2. Write a new split preparation script.
3. Update the config files with the new dataset paths and number of classes.

The training loop, evaluation code, and comparison tools require no changes.

---

## 8. Expected Results

The thesis will produce:

1. **Quantitative comparison**: A table of IoU, Dice, F1, Precision, and Recall for both models on the MVTec AD test set, broken down by category and aggregated overall.

2. **Per-category analysis**: Identification of categories where CNNs outperform Transformers and vice versa, with hypotheses about why (texture vs. structural defects, defect size, etc.).

3. **Training dynamics**: Learning curves (loss and IoU over epochs) showing convergence behavior differences between the two architectures.

4. **Qualitative examples**: Side-by-side prediction visualizations highlighting cases where one model succeeds and the other fails.

5. **Statistical significance**: Paired statistical tests (using per-category results as samples) to determine whether observed differences are statistically significant.

6. **Efficiency analysis**: Training time, inference speed, memory usage, and parameter count comparison.

---

## 9. Key Design Decisions (Summary)

| Decision | Rationale |
|----------|-----------|
| **Unified interface (`BaseSegmentationModel`)** | Both models implement the same abstract methods, so training, evaluation, and comparison code works identically for either architecture. Swapping models requires only changing the config file. |
| **60/20/20 split on the test set** | MVTec AD's official `train/` folder contains only defect-free (good) samples, which are useless for supervised segmentation. All defective images come from `test/`, so we split that set into train/val/test to have labeled defects in every partition. |
| **Binary segmentation (defect vs. background)** | The thesis focuses on detecting whether a pixel is defective, not classifying defect types. This simplifies the problem and makes cross-category comparison meaningful. |
| **Simple file-based logging** | CSV and plain-text logs ensure full reproducibility without depending on external services (e.g., W&B). Results can be inspected with any text editor or spreadsheet tool. |
| **Two architectures (CNN vs. Transformer)** | The core contribution is comparing a CNN-based approach (HRNet+OCR) against a Transformer-based approach (SegFormer) on the same task, dataset, and evaluation protocol. |
| **Combined loss (CE + Dice)** | Cross-entropy alone is dominated by the background class. Dice loss directly optimizes region overlap. The combination handles class imbalance while maintaining stable gradients. |
| **ImageNet pretrained backbones** | With only ~5000 labeled samples, training from scratch would underfit. Transfer learning from ImageNet provides strong general features. |
| **Albumentations for augmentation** | Albumentations applies identical geometric transforms to both image and mask, preventing misalignment. It is also significantly faster than torchvision transforms. |
