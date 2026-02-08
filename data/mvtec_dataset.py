"""
MVTec AD Dataset implementation for anomaly detection and segmentation.

This module provides a PyTorch Dataset class for loading MVTec AD dataset
samples with support for image augmentation and proper mask handling.
"""

import json
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class MVTecADDataset(Dataset):
    """
    PyTorch Dataset for MVTec Anomaly Detection dataset.

    This dataset handles loading images and their corresponding segmentation masks
    for anomaly detection tasks. It supports both normal ("good") samples and
    defective samples with pixel-level annotations.

    Attributes:
        samples: List of sample dictionaries loaded from the split file.
        transform: Optional augmentation transform (Albumentations style).
        target_size: Target size for resizing images and masks.
        normalize: Whether to apply ImageNet normalization.

    Example:
        >>> dataset = MVTecADDataset(
        ...     split_file="splits/train.json",
        ...     transform=albumentations_transform,
        ...     target_size=(512, 512),
        ...     normalize=True
        ... )
        >>> sample = dataset[0]
        >>> print(sample["pixel_values"].shape)  # torch.Size([3, 512, 512])
        >>> print(sample["labels"].shape)  # torch.Size([512, 512])
    """

    # ImageNet normalization constants
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(
        self,
        split_file: str,
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (512, 512),
        normalize: bool = True
    ) -> None:
        """
        Initialize the MVTec AD Dataset.

        Args:
            split_file: Path to JSON file containing sample information.
                        Expected format from prepare_splits.py with fields:
                        - image_path: str
                        - mask_path: Optional[str]
                        - category: str
                        - defect_type: str
                        - label: int (0 for good, 1 for defect)
            transform: Optional callable for data augmentation.
                      Should accept image= and mask= keyword arguments
                      (Albumentations style) and return a dict with
                      "image" and "mask" keys.
            target_size: Tuple of (height, width) for resizing images and masks.
                        Defaults to (512, 512).
            normalize: Whether to apply ImageNet normalization to pixel values.
                      Defaults to True.

        Raises:
            FileNotFoundError: If the split file does not exist.
            json.JSONDecodeError: If the split file is not valid JSON.
            ValueError: If the split file is empty or has invalid format.
        """
        self.split_file = Path(split_file)
        self.transform = transform
        self.target_size = target_size
        self.normalize = normalize

        # Load samples from split file
        self.samples = self._load_split_file()

        if len(self.samples) == 0:
            raise ValueError(f"No samples found in split file: {split_file}")

    def _load_split_file(self) -> list:
        """
        Load and validate the split file.

        Returns:
            List of sample dictionaries.

        Raises:
            FileNotFoundError: If the split file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        if not self.split_file.exists():
            raise FileNotFoundError(f"Split file not found: {self.split_file}")

        with open(self.split_file, "r", encoding="utf-8") as f:
            samples = json.load(f)

        # Validate that samples is a list
        if not isinstance(samples, list):
            raise ValueError(
                f"Expected list of samples in split file, got {type(samples).__name__}"
            )

        return samples

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single sample from the dataset.

        Args:
            idx: Index of the sample to retrieve.

        Returns:
            Dictionary containing:
                - pixel_values: torch.Tensor of shape [3, H, W] with image data.
                - labels: torch.Tensor of shape [H, W] with binary mask
                         (0: background, 1: defect).
                - metadata: dict with category, defect_type, and filename.

        Raises:
            IndexError: If idx is out of range.
            FileNotFoundError: If image or mask file does not exist.
            IOError: If image or mask cannot be loaded.
        """
        if idx < 0 or idx >= len(self.samples):
            raise IndexError(
                f"Index {idx} out of range for dataset with {len(self.samples)} samples"
            )

        sample_info = self.samples[idx]

        # Load image
        image = self._load_image(sample_info["image_path"])

        # Load or create mask
        mask = self._load_mask(sample_info)

        # Apply transforms if provided
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        # Resize to target size if not already done by transforms
        image, mask = self._resize_if_needed(image, mask)

        # Convert to tensors
        pixel_values = self._image_to_tensor(image)
        labels = self._mask_to_tensor(mask)

        # Build metadata
        metadata = {
            "category": sample_info.get("category", "unknown"),
            "defect_type": sample_info.get("defect_type", "unknown"),
            "filename": Path(sample_info["image_path"]).name
        }

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "metadata": metadata
        }

    def _load_image(self, image_path: str) -> np.ndarray:
        """
        Load an image from disk as RGB numpy array.

        Args:
            image_path: Path to the image file.

        Returns:
            Numpy array of shape [H, W, 3] with RGB values in [0, 255].

        Raises:
            FileNotFoundError: If the image file does not exist.
            IOError: If the image cannot be loaded.
        """
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            image = Image.open(image_path).convert("RGB")
            return np.array(image)
        except Exception as e:
            raise IOError(f"Failed to load image {image_path}: {e}") from e

    def _load_mask(self, sample_info: Dict[str, Any]) -> np.ndarray:
        """
        Load mask from disk or create zero mask for "good" samples.

        Args:
            sample_info: Dictionary containing sample information.

        Returns:
            Numpy array of shape [H, W] with binary values (0 or 1).

        Raises:
            FileNotFoundError: If mask file is specified but does not exist.
            IOError: If mask cannot be loaded.
        """
        mask_path = sample_info.get("mask_path")

        # For "good" samples or missing mask, create all-zeros mask
        if mask_path is None or sample_info.get("defect_type") == "good":
            # Load image to get dimensions
            image_path = Path(sample_info["image_path"])
            with Image.open(image_path) as img:
                width, height = img.size
            return np.zeros((height, width), dtype=np.uint8)

        mask_path = Path(mask_path)

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        try:
            mask = Image.open(mask_path).convert("L")  # Load as grayscale
            mask = np.array(mask)

            # Convert mask: 255 -> 1, 0 -> 0 (binary defect segmentation)
            # Handle potential intermediate values by thresholding
            mask = (mask > 127).astype(np.uint8)

            return mask
        except Exception as e:
            raise IOError(f"Failed to load mask {mask_path}: {e}") from e

    def _resize_if_needed(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resize image and mask to target size if dimensions don't match.

        Args:
            image: Image array of shape [H, W, 3].
            mask: Mask array of shape [H, W].

        Returns:
            Tuple of (resized_image, resized_mask).
        """
        target_h, target_w = self.target_size

        # Check if resize is needed
        if image.shape[0] == target_h and image.shape[1] == target_w:
            return image, mask

        # Resize image using PIL for better quality
        image_pil = Image.fromarray(image)
        image_pil = image_pil.resize((target_w, target_h), Image.BILINEAR)
        image = np.array(image_pil)

        # Resize mask using nearest neighbor to preserve binary values
        mask_pil = Image.fromarray(mask)
        mask_pil = mask_pil.resize((target_w, target_h), Image.NEAREST)
        mask = np.array(mask_pil)

        return image, mask

    def _image_to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """
        Convert image numpy array to normalized tensor.

        Args:
            image: Image array of shape [H, W, 3] with values in [0, 255].

        Returns:
            Tensor of shape [3, H, W] with normalized values.
        """
        # Convert to float and scale to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Apply ImageNet normalization if requested
        if self.normalize:
            mean = np.array(self.IMAGENET_MEAN, dtype=np.float32)
            std = np.array(self.IMAGENET_STD, dtype=np.float32)
            image = (image - mean) / std

        # Convert to tensor and change from [H, W, C] to [C, H, W]
        tensor = torch.from_numpy(image).permute(2, 0, 1)

        return tensor

    def _mask_to_tensor(self, mask: np.ndarray) -> torch.Tensor:
        """
        Convert mask numpy array to tensor.

        Args:
            mask: Mask array of shape [H, W] with binary values.

        Returns:
            Tensor of shape [H, W] with values in {0, 1}.
        """
        # Ensure binary values
        mask = mask.astype(np.int64)

        return torch.from_numpy(mask)

    def get_sample_info(self, idx: int) -> Dict[str, Any]:
        """
        Get raw sample information without loading images.

        Args:
            idx: Index of the sample.

        Returns:
            Dictionary with sample metadata from the split file.
        """
        if idx < 0 or idx >= len(self.samples):
            raise IndexError(
                f"Index {idx} out of range for dataset with {len(self.samples)} samples"
            )
        return self.samples[idx].copy()

    @property
    def categories(self) -> list:
        """Get list of unique categories in the dataset."""
        return list(set(s.get("category", "unknown") for s in self.samples))

    @property
    def defect_types(self) -> list:
        """Get list of unique defect types in the dataset."""
        return list(set(s.get("defect_type", "unknown") for s in self.samples))

    def get_category_samples(self, category: str) -> list:
        """
        Get indices of all samples belonging to a specific category.

        Args:
            category: Category name to filter by.

        Returns:
            List of sample indices for the specified category.
        """
        return [
            i for i, s in enumerate(self.samples)
            if s.get("category") == category
        ]

    def get_defect_samples(self) -> list:
        """
        Get indices of all defective samples.

        Returns:
            List of sample indices that have defects (label == 1).
        """
        return [
            i for i, s in enumerate(self.samples)
            if s.get("label", 0) == 1 or s.get("defect_type") != "good"
        ]

    def get_good_samples(self) -> list:
        """
        Get indices of all normal ("good") samples.

        Returns:
            List of sample indices that are normal (label == 0).
        """
        return [
            i for i, s in enumerate(self.samples)
            if s.get("label", 0) == 0 or s.get("defect_type") == "good"
        ]
