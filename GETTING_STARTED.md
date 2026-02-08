# Getting Started

A quick start guide for training semantic segmentation models (SegFormer and HRNet+OCR) on the MVTec AD dataset for defect detection.

## 1. Prerequisites

### Hardware Requirements

- **GPU (Recommended)**: NVIDIA GPU with at least 8GB VRAM (16GB+ recommended for larger models)
- **RAM**: 16GB minimum, 32GB recommended
- **Storage**: ~5GB for MVTec AD dataset, plus space for checkpoints

### Software Requirements

- Python 3.8 or higher
- CUDA 11.7+ (for GPU support)
- Git

## 2. Quick Setup

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd tesi
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- PyTorch 2.0+ with torchvision
- Transformers (for SegFormer)
- Albumentations (data augmentation)
- scikit-learn, pandas (evaluation)
- PyYAML (configuration)

### Step 4: Download MVTec AD Dataset

Download from the official source: https://www.mvtec.com/company/research/datasets/mvtec-ad

Extract to a directory (e.g., `data/mvtec_anomaly_detection/`):

```
data/mvtec_anomaly_detection/
    bottle/
    cable/
    capsule/
    ... (15 categories total)
```

### Step 5: Verify Dataset Structure

Each category should have:
```
category/
    train/good/           # Defect-free images (used for anomaly detection)
    test/good/            # Defect-free test images
    test/<defect_type>/   # Defective samples
    ground_truth/<defect_type>/  # Binary segmentation masks
```

### Step 6: Generate Data Splits

```bash
python data/prepare_splits.py \
    --data-root data/mvtec_anomaly_detection \
    --output-dir splits \
    --train-ratio 0.6 \
    --val-ratio 0.2 \
    --test-ratio 0.2 \
    --seed 42
```

This creates:
- `splits/mvtec_train.json`
- `splits/mvtec_val.json`
- `splits/mvtec_test.json`

## 3. Quick Training Example

### Train SegFormer with Default Config

Create a config file `configs/my_experiment.yaml`:

```yaml
model:
  type: segformer
  variant: b2
  num_classes: 2
  pretrained: true

data:
  train_split: splits/mvtec_train.json
  val_split: splits/mvtec_val.json
  batch_size: 8
  num_workers: 4
  target_size: [512, 512]

training:
  max_epochs: 100
  optimizer:
    type: adamw
    lr: 0.0001
    weight_decay: 0.01
  scheduler:
    type: cosine
    T_max: 100
  loss:
    type: combined
    losses:
      - {type: cross_entropy, weight: 1.0}
      - {type: dice, weight: 0.5}

experiment:
  name: segformer_b2_mvtec
  output_dir: experiments
```

Run training:

```bash
python scripts/train.py --config configs/my_experiment.yaml --seed 42
```

### Monitor Training Progress

Training logs will show:
- Loss values per iteration
- Validation metrics (IoU, pixel accuracy) per epoch
- Best model checkpoints saved automatically

Output structure:
```
experiments/segformer_b2_mvtec/
    checkpoints/
        best_model.pth
        checkpoint_epoch_50.pth
    logs/
        training.log
    results.yaml
```

### Expected Outputs

After training completes, you should see:
- Best IoU score and corresponding epoch
- Total training time
- Final results saved to `results.yaml`

## 4. Quick Evaluation Example

### Evaluate Trained Model

```bash
python scripts/evaluate.py \
    --checkpoint experiments/segformer_b2_mvtec/checkpoints/best_model.pth \
    --config configs/my_experiment.yaml \
    --split test \
    --save-predictions
```

### View Results

Results are saved to the checkpoint directory:
```
experiments/segformer_b2_mvtec/checkpoints/evaluation/test/
    evaluation_results.json    # Full metrics
    per_class_metrics.csv      # Per-class breakdown
    summary.txt                # Human-readable summary
    confusion_matrix.png       # Visualization
    visualizations/            # Sample predictions
```

Key metrics reported:
- **Mean IoU**: Primary segmentation metric
- **Pixel Accuracy**: Overall classification accuracy
- **Dice Score**: Alternative overlap metric
- **Per-class IoU**: Performance on each class

## 5. Next Steps

### Customize Configurations

Modify config files to experiment with:
- Different model variants (`b0`-`b5` for SegFormer)
- Learning rates and schedulers
- Data augmentation settings
- Loss function combinations

### Train HRNet+OCR

```yaml
model:
  type: hrnet_ocr
  variant: w48
  num_classes: 2
  pretrained: true
  ocr_mid_channels: 512
  ocr_key_channels: 256
```

```bash
python scripts/train.py --config configs/hrnet_ocr.yaml
```

### Compare Models

After training both models:

```bash
python scripts/compare_models.py \
    --checkpoints experiments/segformer_b2_mvtec/checkpoints/best_model.pth \
                  experiments/hrnet_w48_mvtec/checkpoints/best_model.pth \
    --split test
```

## 6. Troubleshooting

### CUDA Errors

**"CUDA out of memory"**
- Reduce `batch_size` in config (try 4 or 2)
- Use a smaller model variant (`b0` or `b1` for SegFormer, `w18` for HRNet)
- Enable gradient accumulation:
  ```yaml
  training:
    gradient_accumulation_steps: 4
  ```

**"CUDA not available"**
- Verify CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- Check NVIDIA drivers: `nvidia-smi`
- Train on CPU (slower): `python scripts/train.py --config ... --device cpu`

### Dataset Not Found

**"Split file not found"**
- Verify `data/prepare_splits.py` was run successfully
- Check paths in your config file match actual file locations
- Use absolute paths if relative paths cause issues

**"Image/mask not found"**
- Verify MVTec AD dataset is fully extracted
- Check dataset structure matches expected format
- Run: `python data/prepare_splits.py --stats splits/mvtec_train.json`

### Out of Memory (RAM)

**"Killed" or memory errors**
- Reduce `num_workers` in config (try 2 or 0)
- Reduce `batch_size`
- Close other applications

### Training Issues

**Loss not decreasing**
- Try lower learning rate (e.g., `1e-5`)
- Check data preprocessing (normalization, augmentation)
- Verify masks are binary (0 and 1 or 0 and 255)

**Validation metrics not improving**
- Increase training epochs
- Add regularization (weight decay, dropout)
- Check for data leakage between train/val splits

### Import Errors

**"ModuleNotFoundError"**
- Ensure virtual environment is activated
- Reinstall requirements: `pip install -r requirements.txt`
- Add project root to PYTHONPATH:
  ```bash
  # Windows
  set PYTHONPATH=%PYTHONPATH%;C:\path\to\tesi

  # Linux/macOS
  export PYTHONPATH=$PYTHONPATH:/path/to/tesi
  ```

---

For more detailed documentation, see the config files in `configs/` and docstrings in the source code.
