#!/usr/bin/env python
"""
MVTec AD official evaluation adapter.

Runs a trained segmentation model on the MVTec AD test set, saves softmax
anomaly probability maps as .tiff files in the directory structure expected
by the official MVTec evaluation toolkit, then computes AU-PRO and AU-ROC.

Usage:
    python scripts/evaluate_mvtec.py \
        --config configs/bottle_segformer.yaml \
        --checkpoint experiments/segformer_bottle/checkpoints/best_model.pth \
        --dataset-base-dir mvtec_ad \
        --output-dir mvtec_results/segformer_bottle

Output:
    <output-dir>/
    ├── anomaly_maps/<category>/test/<defect_type>/*.tiff
    └── metrics.json   (AU-PRO, AU-ROC, plus our IoU/Dice/F1)
"""

import argparse
import json
import sys
from datetime import datetime
from os import listdir
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tifffile
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse model building from evaluate.py
from scripts.evaluate import build_model, load_config

# MVTec evaluation toolkit — add to path so its internal imports work
MVTEC_EVAL_DIR = PROJECT_ROOT / "mvtec_ad_evaluation"
sys.path.insert(0, str(MVTEC_EVAL_DIR))
from evaluate_experiment import parse_dataset_files, calculate_au_pro_au_roc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate anomaly maps and run MVTec official evaluation"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to model YAML config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pth)"
    )
    parser.add_argument(
        "--dataset-base-dir", type=str, default="mvtec_ad",
        help="Base directory of the MVTec AD dataset (default: mvtec_ad)"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True,
        help="Directory for anomaly maps and metrics output"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device (cuda/cpu, default: auto)"
    )
    parser.add_argument(
        "--pro-integration-limit", type=float, default=0.3,
        help="FPR integration limit for AU-PRO (default: 0.3)"
    )
    return parser.parse_args()


def get_category_from_config(config: dict) -> str:
    """Extract the category name from config.

    Tries experiment name first (e.g. 'segformer_bottle' -> 'bottle'),
    then falls back to data split paths.
    """
    # Try experiment name
    exp_name = config.get("experiment", {}).get("name", "")
    for model_prefix in ("segformer_", "hrnet_ocr_"):
        if exp_name.startswith(model_prefix):
            return exp_name[len(model_prefix):]

    # Try split file path (e.g. "splits/bottle/test.json")
    test_split = config.get("data", {}).get("test_split", "")
    parts = Path(test_split).parts
    if len(parts) >= 2:
        return parts[-2]

    raise ValueError(
        "Cannot determine category from config. "
        "Set experiment.name to '<model_type>_<category>'."
    )


def generate_anomaly_maps(
    model: torch.nn.Module,
    category: str,
    dataset_base_dir: Path,
    output_dir: Path,
    target_size: tuple[int, int],
    device: torch.device,
) -> None:
    """Run inference on all test images and save anomaly maps as .tiff.

    Walks mvtec_ad/<category>/test/<defect_type>/*.png, runs the model,
    extracts softmax probability of the defect class, upsamples to the
    original image size, and saves as .tiff.
    """
    test_dir = dataset_base_dir / category / "test"
    anomaly_maps_dir = output_dir / "anomaly_maps"

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    # Iterate over defect subdirectories
    defect_types = sorted([
        d for d in listdir(str(test_dir))
        if (test_dir / d).is_dir()
    ])

    total_images = 0
    for defect_type in defect_types:
        src_dir = test_dir / defect_type
        dst_dir = anomaly_maps_dir / category / "test" / defect_type
        dst_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted([
            f for f in listdir(str(src_dir))
            if f.lower().endswith(".png")
        ])

        for img_name in tqdm(image_files, desc=f"  {defect_type}", leave=False):
            stem = Path(img_name).stem  # e.g. "000"

            # Load original image
            img_path = src_dir / img_name
            image = Image.open(img_path).convert("RGB")
            original_size = image.size  # (W, H)
            original_hw = (original_size[1], original_size[0])

            # Preprocess: resize to model target_size, normalize
            resized = image.resize(
                (target_size[1], target_size[0]), Image.BILINEAR
            )
            tensor = transforms.functional.to_tensor(resized)  # [3, H, W]
            tensor = normalize(tensor)
            pixel_values = tensor.unsqueeze(0).to(device)  # [1, 3, H, W]

            # Forward pass
            with torch.no_grad():
                outputs = model(pixel_values)
                if isinstance(outputs, dict):
                    logits = outputs["logits"]
                else:
                    logits = outputs

            # Upsample to original image size
            upsampled = F.interpolate(
                logits,
                size=original_hw,
                mode="bilinear",
                align_corners=False,
            )

            # Softmax → anomaly probability (class 1)
            probs = torch.softmax(upsampled, dim=1)
            anomaly_map = probs[0, 1].cpu().numpy().astype(np.float32)

            # Save as .tiff
            tiff_path = dst_dir / f"{stem}.tiff"
            tifffile.imwrite(str(tiff_path), anomaly_map)
            total_images += 1

    print(f"Generated {total_images} anomaly maps in {anomaly_maps_dir}")


def main():
    args = parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load config
    config = load_config(args.config)
    model_config = config["model"]
    data_config = config.get("data", {})
    target_size = data_config.get("target_size", [512, 512])
    if isinstance(target_size, list):
        target_size = tuple(target_size)

    category = get_category_from_config(config)
    print(f"Category: {category}")

    # Build and load model
    model = build_model(model_config)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    model_name = checkpoint.get("model_name", model_config.get("type", "unknown"))
    print(f"Model: {model_name}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_base_dir = Path(args.dataset_base_dir)

    # Step 1: Generate anomaly maps
    print(f"\nGenerating anomaly maps for '{category}'...")
    generate_anomaly_maps(
        model=model,
        category=category,
        dataset_base_dir=dataset_base_dir,
        output_dir=output_dir,
        target_size=target_size,
        device=device,
    )

    # Free GPU memory before evaluation
    model.cpu()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2: Run MVTec official evaluation
    anomaly_maps_dir = str(output_dir / "anomaly_maps")
    print(f"\nRunning MVTec official evaluation...")
    print(f"  Dataset: {dataset_base_dir}")
    print(f"  Anomaly maps: {anomaly_maps_dir}")

    gt_filenames, prediction_filenames = parse_dataset_files(
        object_name=category,
        dataset_base_dir=str(dataset_base_dir),
        anomaly_maps_dir=anomaly_maps_dir,
    )

    au_pro, au_roc, pro_curve, roc_curve = calculate_au_pro_au_roc(
        gt_filenames,
        prediction_filenames,
        integration_limit=args.pro_integration_limit,
    )

    # Step 3: Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "config": args.config,
        "checkpoint": args.checkpoint,
        "category": category,
        "model_name": model_name,
        "device": str(device),
        "mvtec_metrics": {
            "au_pro": float(au_pro),
            "au_roc": float(au_roc),
            "pro_integration_limit": args.pro_integration_limit,
        },
    }

    results_path = output_dir / "metrics.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print("MVTEC EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Category:    {category}")
    print(f"  Model:       {model_name}")
    print(f"  AU-PRO:      {au_pro:.4f}  (FPR limit: {args.pro_integration_limit})")
    print(f"  AU-ROC:      {au_roc:.4f}")
    print(f"{'='*60}")
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
