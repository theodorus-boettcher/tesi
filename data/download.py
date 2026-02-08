"""
MVTec AD Dataset Download Instructions and Verification

The MVTec Anomaly Detection (MVTec AD) dataset is available for download from:
https://www.mvtec.com/company/research/datasets/mvtec-ad

IMPORTANT: The dataset requires manual download through a form-based process.
Automated downloading is not supported.

License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
         (CC BY-NC-SA 4.0)
         https://creativecommons.org/licenses/by-nc-sa/4.0/

Citation:
    Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger,
    "MVTec AD -- A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
    in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

    Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger, and Carsten Steger,
    "The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for
    Unsupervised Anomaly Detection", International Journal of Computer Vision, 2021.
"""

import os
from pathlib import Path
from typing import Tuple, List, Dict

# MVTec AD dataset categories (15 total)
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
    "zipper",
]

# Expected directory structure for each category
EXPECTED_SUBDIRS = ["train", "test", "ground_truth"]


def print_download_instructions() -> None:
    """Print instructions for downloading the MVTec AD dataset."""
    instructions = """
================================================================================
                    MVTec AD Dataset Download Instructions
================================================================================

The MVTec Anomaly Detection (MVTec AD) dataset must be downloaded manually.

DOWNLOAD STEPS:
---------------
1. Visit the official MVTec AD dataset page:
   https://www.mvtec.com/company/research/datasets/mvtec-ad

2. Fill out the download request form with your information

3. You will receive a download link via email

4. Download the full dataset archive (approximately 4.9 GB)

5. Extract the archive to this directory:
   {data_dir}

EXPECTED STRUCTURE AFTER EXTRACTION:
------------------------------------
{data_dir}/
├── bottle/
│   ├── train/
│   │   └── good/
│   ├── test/
│   │   ├── good/
│   │   ├── broken_large/
│   │   ├── broken_small/
│   │   └── contamination/
│   └── ground_truth/
│       ├── broken_large/
│       ├── broken_small/
│       └── contamination/
├── cable/
│   ├── train/
│   ├── test/
│   └── ground_truth/
├── ... (13 more categories)
└── zipper/
    ├── train/
    ├── test/
    └── ground_truth/

CATEGORIES (15 total):
----------------------
{categories}

LICENSE:
--------
The MVTec AD dataset is released under the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0).

This means you are free to:
- Share: copy and redistribute the material in any medium or format
- Adapt: remix, transform, and build upon the material

Under the following terms:
- Attribution: You must give appropriate credit and cite the papers
- NonCommercial: You may not use the material for commercial purposes
- ShareAlike: If you remix or transform, you must distribute under the same license

Full license: https://creativecommons.org/licenses/by-nc-sa/4.0/

================================================================================
"""
    data_dir = Path(__file__).parent.resolve()
    categories_str = ", ".join(MVTEC_CATEGORIES)
    print(instructions.format(data_dir=data_dir, categories=categories_str))


def verify_dataset(data_dir: str = None) -> Tuple[bool, Dict[str, List[str]]]:
    """
    Verify that the MVTec AD dataset is properly downloaded and structured.

    Args:
        data_dir: Path to the data directory. If None, uses the directory
                  containing this script.

    Returns:
        Tuple of (is_valid, report) where:
        - is_valid: True if all categories and subdirectories are present
        - report: Dictionary with 'found', 'missing', and 'incomplete' categories
    """
    if data_dir is None:
        data_dir = Path(__file__).parent.resolve()
    else:
        data_dir = Path(data_dir).resolve()

    report = {
        "found": [],
        "missing": [],
        "incomplete": [],
        "details": {},
    }

    print(f"\nVerifying MVTec AD dataset in: {data_dir}\n")
    print("-" * 60)

    for category in MVTEC_CATEGORIES:
        category_path = data_dir / category

        if not category_path.exists():
            report["missing"].append(category)
            report["details"][category] = "Directory not found"
            print(f"[MISSING]    {category}/")
            continue

        # Check for required subdirectories
        missing_subdirs = []
        for subdir in EXPECTED_SUBDIRS:
            subdir_path = category_path / subdir
            if not subdir_path.exists():
                missing_subdirs.append(subdir)

        if missing_subdirs:
            report["incomplete"].append(category)
            report["details"][category] = f"Missing: {', '.join(missing_subdirs)}"
            print(f"[INCOMPLETE] {category}/ - Missing: {', '.join(missing_subdirs)}")
        else:
            # Additional check: verify train/good exists and has images
            train_good = category_path / "train" / "good"
            if train_good.exists():
                image_count = len(list(train_good.glob("*.png")))
                if image_count > 0:
                    report["found"].append(category)
                    report["details"][category] = f"OK ({image_count} training images)"
                    print(f"[OK]         {category}/ ({image_count} training images)")
                else:
                    report["incomplete"].append(category)
                    report["details"][category] = "train/good/ is empty"
                    print(f"[INCOMPLETE] {category}/ - train/good/ is empty")
            else:
                report["incomplete"].append(category)
                report["details"][category] = "train/good/ not found"
                print(f"[INCOMPLETE] {category}/ - train/good/ not found")

    print("-" * 60)

    # Summary
    total = len(MVTEC_CATEGORIES)
    found = len(report["found"])
    missing = len(report["missing"])
    incomplete = len(report["incomplete"])

    print(f"\nSummary:")
    print(f"  Total categories expected: {total}")
    print(f"  Found and complete:        {found}")
    print(f"  Missing:                   {missing}")
    print(f"  Incomplete:                {incomplete}")

    is_valid = found == total

    if is_valid:
        print("\n[SUCCESS] Dataset verification passed! All categories are present.")
    else:
        print("\n[WARNING] Dataset verification failed.")
        if missing > 0:
            print(f"  Missing categories: {', '.join(report['missing'])}")
        if incomplete > 0:
            print(f"  Incomplete categories: {', '.join(report['incomplete'])}")
        print("\nPlease download the complete dataset following the instructions above.")

    return is_valid, report


def get_category_info(data_dir: str = None) -> Dict[str, Dict]:
    """
    Get detailed information about each category in the dataset.

    Args:
        data_dir: Path to the data directory.

    Returns:
        Dictionary mapping category names to their information.
    """
    if data_dir is None:
        data_dir = Path(__file__).parent.resolve()
    else:
        data_dir = Path(data_dir).resolve()

    info = {}

    for category in MVTEC_CATEGORIES:
        category_path = data_dir / category
        category_info = {
            "exists": category_path.exists(),
            "train_images": 0,
            "test_good_images": 0,
            "test_defect_images": 0,
            "defect_types": [],
        }

        if category_path.exists():
            # Count training images
            train_good = category_path / "train" / "good"
            if train_good.exists():
                category_info["train_images"] = len(list(train_good.glob("*.png")))

            # Count test images and defect types
            test_dir = category_path / "test"
            if test_dir.exists():
                for subdir in test_dir.iterdir():
                    if subdir.is_dir():
                        image_count = len(list(subdir.glob("*.png")))
                        if subdir.name == "good":
                            category_info["test_good_images"] = image_count
                        else:
                            category_info["test_defect_images"] += image_count
                            category_info["defect_types"].append(subdir.name)

        info[category] = category_info

    return info


def print_dataset_statistics(data_dir: str = None) -> None:
    """
    Print detailed statistics about the dataset.

    Args:
        data_dir: Path to the data directory.
    """
    info = get_category_info(data_dir)

    print("\n" + "=" * 80)
    print("                        MVTec AD Dataset Statistics")
    print("=" * 80)
    print(f"\n{'Category':<15} {'Train':>8} {'Test OK':>10} {'Test Defect':>12} {'Defect Types'}")
    print("-" * 80)

    total_train = 0
    total_test_good = 0
    total_test_defect = 0

    for category, cat_info in info.items():
        if cat_info["exists"]:
            defect_str = ", ".join(cat_info["defect_types"][:3])
            if len(cat_info["defect_types"]) > 3:
                defect_str += "..."
            print(
                f"{category:<15} {cat_info['train_images']:>8} "
                f"{cat_info['test_good_images']:>10} {cat_info['test_defect_images']:>12} "
                f"{defect_str}"
            )
            total_train += cat_info["train_images"]
            total_test_good += cat_info["test_good_images"]
            total_test_defect += cat_info["test_defect_images"]
        else:
            print(f"{category:<15} {'[NOT FOUND]':>8}")

    print("-" * 80)
    print(f"{'TOTAL':<15} {total_train:>8} {total_test_good:>10} {total_test_defect:>12}")
    print("=" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="MVTec AD Dataset Download Instructions and Verification"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that the dataset is properly downloaded",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print detailed dataset statistics",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to the data directory (default: directory containing this script)",
    )

    args = parser.parse_args()

    if args.verify:
        verify_dataset(args.data_dir)
    elif args.stats:
        print_dataset_statistics(args.data_dir)
    else:
        print_download_instructions()
        print("\nUse --verify to check if the dataset is properly downloaded.")
        print("Use --stats to print detailed dataset statistics.")
