# Phase 6: MVTec Official Evaluation Integration

## Context
The thesis needs both custom segmentation metrics (IoU, Dice — already in `evaluation/metrics.py`) and official MVTec anomaly detection metrics (AU-PRO, AU-ROC). The official toolkit at `mvtec_ad_evaluation/` expects **anomaly probability maps** saved as `.tiff` files in a specific directory structure. We need an adapter script that takes a trained model, runs inference on the test set, saves softmax probability maps as TIFF, then calls the official toolkit.

---

## New file: `scripts/evaluate_mvtec.py`

### CLI interface
```bash
python scripts/evaluate_mvtec.py \
    --config configs/bottle_segformer.yaml \
    --checkpoint experiments/segformer_bottle/checkpoints/best_model.pth \
    --dataset-base-dir mvtec_ad \
    --output-dir mvtec_results/segformer_bottle
```

### What it does (step by step)

1. **Load model** — reuse `build_model()` and `load_config()` from `scripts/evaluate.py`
2. **Walk the dataset test directory** — for the category in the config, iterate `mvtec_ad/<category>/test/<defect_type>/*.png`
3. **For each test image**:
   - Load and preprocess (resize to model target_size, ImageNet normalize)
   - Forward pass → get logits `[1, 2, H', W']`
   - Upsample logits to **original image size** (not target_size)
   - Apply softmax → extract class-1 (anomaly) probability → `[H, W]` float32 numpy array
   - Save as `.tiff` in the MVTec-expected structure: `<output-dir>/anomaly_maps/<category>/test/<defect_type>/<stem>.tiff`
4. **Call MVTec evaluation** — import and invoke functions from `mvtec_ad_evaluation/` directly (not subprocess):
   - `parse_dataset_files(category, dataset_base_dir, anomaly_maps_dir)`
   - `calculate_au_pro_au_roc(gt_filenames, prediction_filenames, integration_limit=0.3)`
5. **Save results** — JSON with AU-PRO, AU-ROC, plus our custom metrics (IoU, Dice, etc.)
6. **Print summary table** to stdout

### Key detail: anomaly maps format
- The MVTec `read_tiff()` receives filenames **without extension** and searches for `.tiff`
- Maps must match original image dimensions (e.g., 900×900 for bottle, varies by category)
- Values: float32 anomaly probabilities in [0, 1]
- File structure mirrors `mvtec_ad/<category>/test/` exactly

### Code reuse

| What | From |
|---|---|
| `build_model()` | `scripts/evaluate.py:80` |
| `load_config()` | `scripts/evaluate.py:74` |
| Checkpoint loading pattern | `scripts/evaluate.py:155-158` |
| `parse_dataset_files()` | `mvtec_ad_evaluation/evaluate_experiment.py:65` |
| `calculate_au_pro_au_roc()` | `mvtec_ad_evaluation/evaluate_experiment.py:117` |
| `compute_metrics()` | `evaluation/metrics.py` (our pixel metrics) |

### Implementation structure

```python
1. parse_args()             — config, checkpoint, dataset-base-dir, output-dir, device
2. generate_anomaly_maps()  — model inference → softmax → save .tiff per image
3. run_mvtec_evaluation()   — call MVTec toolkit functions, return AU-PRO + AU-ROC
4. run_custom_metrics()     — threshold anomaly maps, compute IoU/Dice/F1 (optional)
5. main()                   — orchestrate, save combined JSON, print table
```

---

## Dependency addition

Add to `requirements.txt`:
```
tifffile>=2021.7.30
```

---

## Verification

- `python scripts/evaluate_mvtec.py --help` — shows usage
- `python scripts/evaluate_mvtec.py --config configs/bottle_segformer.yaml --checkpoint <path> --dataset-base-dir mvtec_ad --output-dir mvtec_results/segformer_bottle` — generates anomaly maps + computes AU-PRO/AU-ROC (needs trained checkpoint + dataset)
- Check output: `mvtec_results/segformer_bottle/anomaly_maps/bottle/test/<defect_type>/*.tiff` exist with correct dimensions
- Check output: `mvtec_results/segformer_bottle/metrics.json` contains `au_pro` and `classification_au_roc`
