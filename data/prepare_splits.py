"""
MVTec AD Dataset Splitting Strategy

This module implements data splitting for the MVTec Anomaly Detection dataset.
Since MVTec AD's train/ folder only contains defect-free images, we use the test/
folder (which contains both defective and good samples) for supervised training.

MVTec AD Structure:
    mvtec_anomaly_detection/
    ├── bottle/
    │   ├── train/
    │   │   └── good/          # Only defect-free images (not used for supervised)
    │   ├── test/
    │   │   ├── good/          # Defect-free test images
    │   │   ├── broken_large/  # Defective samples
    │   │   ├── broken_small/
    │   │   └── contamination/
    │   └── ground_truth/
    │       ├── broken_large/  # Binary masks for defects
    │       ├── broken_small/
    │       └── contamination/
    └── ... (14 more categories)
"""

import os
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


# All 15 MVTec AD categories
MVTEC_CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper"
]

# Image extensions to look for
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files in a directory."""
    if not directory.exists():
        return []
    return [
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]


def collect_category_samples(
    category_path: Path,
    category_name: str,
    include_good_samples: bool = True,
    good_sample_ratio: float = 0.2
) -> List[Dict]:
    """
    Collect all samples for a single category.

    Args:
        category_path: Path to the category folder (e.g., mvtec/bottle/)
        category_name: Name of the category
        include_good_samples: Whether to include defect-free samples
        good_sample_ratio: Ratio of good samples to include (relative to defective)

    Returns:
        List of sample dictionaries with image, mask, category, defect_type
    """
    samples = []
    test_path = category_path / "test"
    ground_truth_path = category_path / "ground_truth"

    if not test_path.exists():
        print(f"Warning: test/ folder not found for {category_name}")
        return samples

    # Get all defect types (subfolders in test/)
    defect_types = [
        d.name for d in test_path.iterdir()
        if d.is_dir() and d.name != "good"
    ]

    # Collect defective samples
    defective_samples = []
    for defect_type in defect_types:
        defect_image_path = test_path / defect_type
        defect_mask_path = ground_truth_path / defect_type

        image_files = get_image_files(defect_image_path)

        for img_file in image_files:
            # Find corresponding mask
            # MVTec masks typically have same name with _mask suffix
            mask_name = img_file.stem + "_mask" + ".png"
            mask_file = defect_mask_path / mask_name

            # Some datasets might not have _mask suffix
            if not mask_file.exists():
                mask_file = defect_mask_path / (img_file.stem + ".png")

            if not mask_file.exists():
                print(f"Warning: Mask not found for {img_file}")
                continue

            sample = {
                "image_path": str(img_file),
                "mask_path": str(mask_file),
                "category": category_name,
                "defect_type": defect_type,
                "is_defective": True,
                "label": 1
            }
            defective_samples.append(sample)

    samples.extend(defective_samples)

    # Optionally include good samples
    if include_good_samples:
        good_path = test_path / "good"
        if good_path.exists():
            good_images = get_image_files(good_path)

            # Calculate how many good samples to include
            num_good = int(len(defective_samples) * good_sample_ratio)
            num_good = min(num_good, len(good_images))

            # Randomly select good samples
            selected_good = random.sample(good_images, num_good) if num_good > 0 else []

            for img_file in selected_good:
                sample = {
                    "image_path": str(img_file),
                    "mask_path": None,  # No mask for good samples
                    "category": category_name,
                    "defect_type": "good",
                    "is_defective": False,
                    "label": 0
                }
                samples.append(sample)

    return samples


def split_samples(
    samples: List[Dict],
    split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
    stratify_by: str = "defect_type"
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split samples into train/val/test sets with stratification.

    Args:
        samples: List of sample dictionaries
        split_ratios: (train_ratio, val_ratio, test_ratio), must sum to 1.0
        seed: Random seed for reproducibility
        stratify_by: Key to stratify by ("defect_type" or "category")

    Returns:
        Tuple of (train_samples, val_samples, test_samples)
    """
    assert abs(sum(split_ratios) - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    random.seed(seed)

    train_ratio, val_ratio, test_ratio = split_ratios

    # Group samples by stratification key
    groups = defaultdict(list)
    for sample in samples:
        key = f"{sample['category']}_{sample[stratify_by]}"
        groups[key].append(sample)

    train_samples, val_samples, test_samples = [], [], []

    # Split each group proportionally
    for group_key, group_samples in groups.items():
        random.shuffle(group_samples)
        n = len(group_samples)

        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        train_samples.extend(group_samples[:train_end])
        val_samples.extend(group_samples[train_end:val_end])
        test_samples.extend(group_samples[val_end:])

    # Shuffle final splits
    random.shuffle(train_samples)
    random.shuffle(val_samples)
    random.shuffle(test_samples)

    return train_samples, val_samples, test_samples


def prepare_mvtec_splits(
    data_root: str,
    output_dir: str,
    split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    include_good_samples: bool = True,
    good_sample_ratio: float = 0.2,
    seed: int = 42,
    mode: str = "all_categories"
) -> Dict[str, str]:
    """
    Prepare MVTec AD dataset splits for supervised training.

    Args:
        data_root: Path to MVTec AD dataset root (e.g., /data/mvtec_anomaly_detection/)
        output_dir: Directory to save JSON split files
        split_ratios: (train_ratio, val_ratio, test_ratio), must sum to 1.0
        include_good_samples: Whether to include defect-free samples
        good_sample_ratio: Ratio of good samples relative to defective samples
        seed: Random seed for reproducibility
        mode: "all_categories" (combined dataset) or "per_category" (separate files)

    Returns:
        Dictionary mapping split names to output file paths
    """
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)

    output_files = {}

    if mode == "all_categories":
        # Collect all samples from all categories
        all_samples = []

        for category in MVTEC_CATEGORIES:
            category_path = data_root / category
            if not category_path.exists():
                print(f"Warning: Category {category} not found at {category_path}")
                continue

            samples = collect_category_samples(
                category_path,
                category,
                include_good_samples,
                good_sample_ratio
            )
            all_samples.extend(samples)
            print(f"Collected {len(samples)} samples from {category}")

        # Split combined dataset
        train, val, test = split_samples(all_samples, split_ratios, seed)

        # Save splits
        splits = {"train": train, "val": val, "test": test}
        for split_name, split_data in splits.items():
            output_path = output_dir / f"mvtec_{split_name}.json"
            with open(output_path, "w") as f:
                json.dump(split_data, f, indent=2)
            output_files[split_name] = str(output_path)
            print(f"Saved {len(split_data)} samples to {output_path}")

        # Save metadata
        metadata = {
            "mode": mode,
            "split_ratios": split_ratios,
            "include_good_samples": include_good_samples,
            "good_sample_ratio": good_sample_ratio,
            "seed": seed,
            "total_samples": len(all_samples),
            "train_samples": len(train),
            "val_samples": len(val),
            "test_samples": len(test),
            "categories": MVTEC_CATEGORIES
        }
        metadata_path = output_dir / "mvtec_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        output_files["metadata"] = str(metadata_path)

    elif mode == "per_category":
        # Create separate splits for each category
        for category in MVTEC_CATEGORIES:
            category_path = data_root / category
            if not category_path.exists():
                print(f"Warning: Category {category} not found at {category_path}")
                continue

            samples = collect_category_samples(
                category_path,
                category,
                include_good_samples,
                good_sample_ratio
            )

            if len(samples) == 0:
                print(f"Warning: No samples found for {category}")
                continue

            train, val, test = split_samples(samples, split_ratios, seed)

            # Save category-specific splits
            category_dir = output_dir / category
            category_dir.mkdir(parents=True, exist_ok=True)

            splits = {"train": train, "val": val, "test": test}
            for split_name, split_data in splits.items():
                output_path = category_dir / f"{split_name}.json"
                with open(output_path, "w") as f:
                    json.dump(split_data, f, indent=2)
                output_files[f"{category}_{split_name}"] = str(output_path)

            print(f"{category}: train={len(train)}, val={len(val)}, test={len(test)}")

        # Save global metadata
        metadata = {
            "mode": mode,
            "split_ratios": split_ratios,
            "include_good_samples": include_good_samples,
            "good_sample_ratio": good_sample_ratio,
            "seed": seed,
            "categories": MVTEC_CATEGORIES
        }
        metadata_path = output_dir / "mvtec_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        output_files["metadata"] = str(metadata_path)

    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'all_categories' or 'per_category'")

    return output_files


def print_dataset_statistics(json_path: str):
    """Print statistics for a split JSON file."""
    with open(json_path, "r") as f:
        data = json.load(f)

    print(f"\nStatistics for {json_path}:")
    print(f"  Total samples: {len(data)}")

    # Count by category
    category_counts = defaultdict(int)
    defect_counts = defaultdict(int)
    defective_count = 0

    for sample in data:
        category_counts[sample["category"]] += 1
        defect_counts[sample["defect_type"]] += 1
        if sample["is_defective"]:
            defective_count += 1

    print(f"  Defective samples: {defective_count}")
    print(f"  Good samples: {len(data) - defective_count}")

    print("\n  By category:")
    for cat, count in sorted(category_counts.items()):
        print(f"    {cat}: {count}")

    print("\n  By defect type:")
    for defect, count in sorted(defect_counts.items()):
        print(f"    {defect}: {count}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare MVTec AD dataset splits for supervised training"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Path to MVTec AD dataset root directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save JSON split files"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Training set ratio (default: 0.6)"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation set ratio (default: 0.2)"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test set ratio (default: 0.2)"
    )
    parser.add_argument(
        "--include-good",
        action="store_true",
        default=True,
        help="Include good (defect-free) samples"
    )
    parser.add_argument(
        "--no-good",
        action="store_true",
        help="Exclude good (defect-free) samples"
    )
    parser.add_argument(
        "--good-ratio",
        type=float,
        default=0.2,
        help="Ratio of good samples relative to defective (default: 0.2)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all_categories", "per_category"],
        default="all_categories",
        help="Split mode: 'all_categories' (combined) or 'per_category' (separate)"
    )
    parser.add_argument(
        "--stats",
        type=str,
        help="Print statistics for an existing JSON split file"
    )

    args = parser.parse_args()

    # Handle --stats option
    if args.stats:
        print_dataset_statistics(args.stats)
        return

    # Validate split ratios
    split_ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if abs(sum(split_ratios) - 1.0) > 1e-6:
        parser.error(f"Split ratios must sum to 1.0, got {sum(split_ratios)}")

    # Handle --no-good flag
    include_good = args.include_good and not args.no_good

    print("=" * 60)
    print("MVTec AD Dataset Splitting")
    print("=" * 60)
    print(f"Data root: {args.data_root}")
    print(f"Output dir: {args.output_dir}")
    print(f"Split ratios: train={args.train_ratio}, val={args.val_ratio}, test={args.test_ratio}")
    print(f"Include good samples: {include_good}")
    print(f"Good sample ratio: {args.good_ratio}")
    print(f"Seed: {args.seed}")
    print(f"Mode: {args.mode}")
    print("=" * 60)

    output_files = prepare_mvtec_splits(
        data_root=args.data_root,
        output_dir=args.output_dir,
        split_ratios=split_ratios,
        include_good_samples=include_good,
        good_sample_ratio=args.good_ratio,
        seed=args.seed,
        mode=args.mode
    )

    print("\n" + "=" * 60)
    print("Output files:")
    for name, path in output_files.items():
        print(f"  {name}: {path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
