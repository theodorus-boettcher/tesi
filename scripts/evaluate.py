#!/usr/bin/env python
"""
Evaluation script for trained segmentation models.

Loads a trained checkpoint, runs inference on the test split,
computes metrics, and saves results.

Usage:
    python scripts/evaluate.py \
        --config configs/bottle_segformer.yaml \
        --checkpoint experiments/segformer_bottle/checkpoints/best_model.pth
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.mvtec_dataset import MVTecADDataset
from models.segformer.model import SegFormerWrapper
from models.hrnet_ocr.model import HRNetOCRWrapper
from evaluation.metrics import compute_metrics


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained segmentation model on the test set"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pth)"
    )
    parser.add_argument(
        "--split", type=str, default="test", choices=["train", "val", "test"],
        help="Which data split to evaluate on (default: test)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device (cuda/cpu, default: auto)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--save-predictions", action="store_true",
        help="Save prediction visualizations"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: experiment_dir/evaluation)"
    )
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(model_config: Dict[str, Any]) -> torch.nn.Module:
    """Build model from config (without loading checkpoint weights yet)."""
    model_type = model_config.get("type", "segformer").lower()
    variant = model_config.get("variant", "b2" if model_type == "segformer" else "w48")
    num_classes = model_config.get("num_classes", 2)

    if model_type == "segformer":
        model = SegFormerWrapper(
            variant=variant,
            num_classes=num_classes,
            pretrained=False,  # We'll load from checkpoint
        )
    elif model_type in ["hrnet_ocr", "hrnet-ocr"]:
        model = HRNetOCRWrapper(
            variant=variant,
            num_classes=num_classes,
            pretrained=False,
            ocr_mid_channels=model_config.get("ocr_mid_channels", 512),
            ocr_key_channels=model_config.get("ocr_key_channels", 256),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def main():
    args = parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load config
    config = load_config(args.config)
    data_config = config["data"]
    model_config = config["model"]

    # Determine which split file to use
    split_key = f"{args.split}_split"
    split_file = data_config.get(split_key)
    if split_file is None:
        raise ValueError(f"No '{split_key}' found in config data section")
    print(f"Evaluating on {args.split} split: {split_file}")

    # Load dataset
    target_size = data_config.get("target_size", [512, 512])
    if isinstance(target_size, list):
        target_size = tuple(target_size)

    dataset = MVTecADDataset(
        split_file=split_file,
        transform=None,
        target_size=target_size,
        normalize=True,
    )
    print(f"Dataset size: {len(dataset)} samples")

    batch_size = args.batch_size or data_config.get("batch_size", 8)
    num_workers = min(data_config.get("num_workers", 4), 2)  # Colab-safe

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # Build model and load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    model_name = checkpoint.get("model_name", model_config.get("type", "unknown"))
    best_metric = checkpoint.get("best_metric", "N/A")
    best_epoch = checkpoint.get("best_epoch", "N/A")
    print(f"Model: {model_name}")
    print(f"Checkpoint best IoU: {best_metric} (epoch {best_epoch})")

    # Run inference
    print("\nRunning evaluation...")
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch["pixel_values"].to(device)
            labels = batch["labels"]

            outputs = model(images)
            if isinstance(outputs, dict):
                logits = outputs.get("logits", outputs.get("out"))
            else:
                logits = outputs

            # Get predictions at the right resolution
            target_size_hw = (labels.shape[1], labels.shape[2])
            predictions = model.get_predictions(logits, target_size_hw)

            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.numpy())

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Compute metrics
    metrics = compute_metrics(all_predictions, all_labels)

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  IoU (defect):    {metrics.get('iou_defect', 0):.4f}")
    print(f"  IoU (background):{metrics.get('iou_background', 0):.4f}")
    print(f"  Mean IoU:        {metrics.get('mean_iou', 0):.4f}")
    print(f"  Dice:            {metrics.get('dice', 0):.4f}")
    print(f"  Precision:       {metrics.get('precision', 0):.4f}")
    print(f"  Recall:          {metrics.get('recall', 0):.4f}")
    print(f"  F1:              {metrics.get('f1', 0):.4f}")
    print("=" * 60)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        experiment_dir = Path(args.checkpoint).parent.parent
        output_dir = experiment_dir / "evaluation"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "checkpoint": args.checkpoint,
        "split": args.split,
        "model_name": model_name,
        "best_epoch": int(best_epoch) if isinstance(best_epoch, (int, float)) else best_epoch,
        "num_samples": len(dataset),
        "metrics": {k: float(v) for k, v in metrics.items()},
    }

    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Save predictions visualization if requested
    if args.save_predictions:
        try:
            import matplotlib.pyplot as plt

            vis_dir = output_dir / "visualizations"
            vis_dir.mkdir(parents=True, exist_ok=True)

            num_viz = min(10, len(all_predictions))
            for i in range(num_viz):
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))

                # Get original image (denormalized)
                sample = dataset[i]
                img = sample["pixel_values"].numpy().transpose(1, 2, 0)
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = np.clip(img * std + mean, 0, 1)

                axes[0].imshow(img)
                axes[0].set_title("Input Image")
                axes[0].axis("off")

                axes[1].imshow(all_labels[i], cmap="gray", vmin=0, vmax=1)
                axes[1].set_title("Ground Truth")
                axes[1].axis("off")

                axes[2].imshow(all_predictions[i], cmap="gray", vmin=0, vmax=1)
                axes[2].set_title("Prediction")
                axes[2].axis("off")

                plt.tight_layout()
                plt.savefig(vis_dir / f"sample_{i:04d}.png", dpi=150)
                plt.close()

            print(f"Saved {num_viz} visualizations to {vis_dir}")
        except ImportError:
            print("matplotlib not available, skipping visualizations")

    print("\nEvaluation complete!")
    return metrics


if __name__ == "__main__":
    main()
