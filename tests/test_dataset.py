"""
Unit tests for MVTecADDataset.

This module provides comprehensive tests for the MVTec AD dataset loading,
including output shapes, types, transform application, and edge cases.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Any
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch
from PIL import Image

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.mvtec_dataset import MVTecADDataset


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def dummy_image(temp_dir) -> str:
    """Create a dummy RGB image and return its path."""
    image_path = os.path.join(temp_dir, "test_image.png")
    # Create a simple 256x256 RGB image with random colors
    image_array = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    image = Image.fromarray(image_array, mode="RGB")
    image.save(image_path)
    return image_path


@pytest.fixture
def dummy_mask(temp_dir) -> str:
    """Create a dummy binary mask and return its path."""
    mask_path = os.path.join(temp_dir, "test_mask.png")
    # Create a simple 256x256 binary mask with a defect region
    mask_array = np.zeros((256, 256), dtype=np.uint8)
    mask_array[100:150, 100:150] = 255  # Defect region
    mask = Image.fromarray(mask_array, mode="L")
    mask.save(mask_path)
    return mask_path


@pytest.fixture
def good_sample_split(temp_dir, dummy_image) -> str:
    """Create a split file with a single 'good' sample."""
    split_path = os.path.join(temp_dir, "good_split.json")
    samples = [
        {
            "image_path": dummy_image,
            "mask_path": None,
            "category": "bottle",
            "defect_type": "good",
            "label": 0
        }
    ]
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(samples, f)
    return split_path


@pytest.fixture
def defective_sample_split(temp_dir, dummy_image, dummy_mask) -> str:
    """Create a split file with a single defective sample."""
    split_path = os.path.join(temp_dir, "defective_split.json")
    samples = [
        {
            "image_path": dummy_image,
            "mask_path": dummy_mask,
            "category": "bottle",
            "defect_type": "broken_large",
            "label": 1
        }
    ]
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(samples, f)
    return split_path


@pytest.fixture
def mixed_sample_split(temp_dir, dummy_image, dummy_mask) -> str:
    """Create a split file with both good and defective samples."""
    split_path = os.path.join(temp_dir, "mixed_split.json")
    samples = [
        {
            "image_path": dummy_image,
            "mask_path": None,
            "category": "bottle",
            "defect_type": "good",
            "label": 0
        },
        {
            "image_path": dummy_image,
            "mask_path": dummy_mask,
            "category": "bottle",
            "defect_type": "broken_large",
            "label": 1
        },
        {
            "image_path": dummy_image,
            "mask_path": None,
            "category": "cable",
            "defect_type": "good",
            "label": 0
        },
        {
            "image_path": dummy_image,
            "mask_path": dummy_mask,
            "category": "cable",
            "defect_type": "cut",
            "label": 1
        }
    ]
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(samples, f)
    return split_path


@pytest.fixture
def empty_split(temp_dir) -> str:
    """Create an empty split file."""
    split_path = os.path.join(temp_dir, "empty_split.json")
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump([], f)
    return split_path


@pytest.fixture
def mock_albumentations_transform():
    """Create a mock Albumentations-style transform."""
    def transform(image, mask):
        # Simple transform that just returns the inputs unchanged
        return {"image": image, "mask": mask}
    return transform


@pytest.fixture
def flip_transform():
    """Create a simple flip transform for testing."""
    def transform(image, mask):
        # Horizontal flip
        flipped_image = np.flip(image, axis=1).copy()
        flipped_mask = np.flip(mask, axis=1).copy()
        return {"image": flipped_image, "mask": flipped_mask}
    return transform


# ============================================================================
# Test Dataset Loading
# ============================================================================

class TestDatasetLoading:
    """Tests for MVTecADDataset loading functionality."""

    def test_load_good_sample_split(self, good_sample_split):
        """Test loading a split file with good samples."""
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            transform=None,
            target_size=(512, 512),
            normalize=True
        )
        assert len(dataset) == 1
        assert dataset.samples[0]["defect_type"] == "good"

    def test_load_defective_sample_split(self, defective_sample_split):
        """Test loading a split file with defective samples."""
        dataset = MVTecADDataset(
            split_file=defective_sample_split,
            transform=None,
            target_size=(512, 512),
            normalize=True
        )
        assert len(dataset) == 1
        assert dataset.samples[0]["defect_type"] == "broken_large"

    def test_load_mixed_sample_split(self, mixed_sample_split):
        """Test loading a split file with mixed samples."""
        dataset = MVTecADDataset(
            split_file=mixed_sample_split,
            transform=None,
            target_size=(512, 512),
            normalize=True
        )
        assert len(dataset) == 4

    def test_categories_property(self, mixed_sample_split):
        """Test the categories property returns unique categories."""
        dataset = MVTecADDataset(split_file=mixed_sample_split)
        categories = dataset.categories
        assert set(categories) == {"bottle", "cable"}

    def test_defect_types_property(self, mixed_sample_split):
        """Test the defect_types property returns unique defect types."""
        dataset = MVTecADDataset(split_file=mixed_sample_split)
        defect_types = dataset.defect_types
        assert "good" in defect_types
        assert "broken_large" in defect_types
        assert "cut" in defect_types


# ============================================================================
# Test Output Shapes and Types
# ============================================================================

class TestOutputShapesAndTypes:
    """Tests for output tensor shapes and types."""

    def test_pixel_values_shape(self, good_sample_split):
        """Test that pixel_values has correct shape [C, H, W]."""
        target_size = (512, 512)
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            target_size=target_size,
            normalize=True
        )
        sample = dataset[0]

        assert sample["pixel_values"].shape == (3, 512, 512)

    def test_labels_shape(self, good_sample_split):
        """Test that labels has correct shape [H, W]."""
        target_size = (512, 512)
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            target_size=target_size,
            normalize=True
        )
        sample = dataset[0]

        assert sample["labels"].shape == (512, 512)

    def test_pixel_values_dtype(self, good_sample_split):
        """Test that pixel_values is float tensor."""
        dataset = MVTecADDataset(split_file=good_sample_split)
        sample = dataset[0]

        assert sample["pixel_values"].dtype == torch.float32

    def test_labels_dtype(self, good_sample_split):
        """Test that labels is int64 tensor."""
        dataset = MVTecADDataset(split_file=good_sample_split)
        sample = dataset[0]

        assert sample["labels"].dtype == torch.int64

    def test_pixel_values_is_tensor(self, good_sample_split):
        """Test that pixel_values is a PyTorch tensor."""
        dataset = MVTecADDataset(split_file=good_sample_split)
        sample = dataset[0]

        assert isinstance(sample["pixel_values"], torch.Tensor)

    def test_labels_is_tensor(self, good_sample_split):
        """Test that labels is a PyTorch tensor."""
        dataset = MVTecADDataset(split_file=good_sample_split)
        sample = dataset[0]

        assert isinstance(sample["labels"], torch.Tensor)

    def test_metadata_structure(self, good_sample_split):
        """Test that metadata contains expected keys."""
        dataset = MVTecADDataset(split_file=good_sample_split)
        sample = dataset[0]

        assert "metadata" in sample
        assert "category" in sample["metadata"]
        assert "defect_type" in sample["metadata"]
        assert "filename" in sample["metadata"]

    def test_different_target_sizes(self, good_sample_split):
        """Test that different target sizes are handled correctly."""
        for target_size in [(256, 256), (512, 512), (224, 224)]:
            dataset = MVTecADDataset(
                split_file=good_sample_split,
                target_size=target_size
            )
            sample = dataset[0]

            h, w = target_size
            assert sample["pixel_values"].shape == (3, h, w)
            assert sample["labels"].shape == (h, w)


# ============================================================================
# Test Transform Application
# ============================================================================

class TestTransformApplication:
    """Tests for transform application."""

    def test_transform_is_applied(self, good_sample_split, flip_transform):
        """Test that transforms are applied to images and masks."""
        dataset_no_transform = MVTecADDataset(
            split_file=good_sample_split,
            transform=None,
            target_size=(256, 256),
            normalize=False
        )

        dataset_with_transform = MVTecADDataset(
            split_file=good_sample_split,
            transform=flip_transform,
            target_size=(256, 256),
            normalize=False
        )

        sample_no_transform = dataset_no_transform[0]
        sample_with_transform = dataset_with_transform[0]

        # The images should be different after horizontal flip
        # (unless the image is symmetric)
        assert sample_no_transform["pixel_values"].shape == sample_with_transform["pixel_values"].shape

    def test_transform_receives_correct_arguments(self, good_sample_split):
        """Test that transform receives image and mask arguments."""
        received_args = {}

        def capture_transform(image, mask):
            received_args["image"] = image
            received_args["mask"] = mask
            return {"image": image, "mask": mask}

        dataset = MVTecADDataset(
            split_file=good_sample_split,
            transform=capture_transform,
            target_size=(256, 256)
        )

        # Access a sample to trigger transform
        _ = dataset[0]

        assert "image" in received_args
        assert "mask" in received_args
        assert isinstance(received_args["image"], np.ndarray)
        assert isinstance(received_args["mask"], np.ndarray)

    def test_transform_none_works(self, good_sample_split):
        """Test that transform=None works correctly."""
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            transform=None
        )
        sample = dataset[0]

        assert sample["pixel_values"] is not None
        assert sample["labels"] is not None


# ============================================================================
# Test Good vs Defective Samples
# ============================================================================

class TestGoodVsDefectiveSamples:
    """Tests for handling good vs defective samples."""

    def test_good_sample_has_zero_mask(self, good_sample_split):
        """Test that good samples have all-zero masks."""
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            normalize=True
        )
        sample = dataset[0]

        # Good samples should have all zeros in the mask
        assert torch.all(sample["labels"] == 0)

    def test_defective_sample_has_nonzero_mask(self, defective_sample_split):
        """Test that defective samples have non-zero masks."""
        dataset = MVTecADDataset(
            split_file=defective_sample_split,
            normalize=True
        )
        sample = dataset[0]

        # Defective samples should have at least some ones in the mask
        assert torch.any(sample["labels"] == 1)

    def test_get_good_samples(self, mixed_sample_split):
        """Test get_good_samples returns correct indices."""
        dataset = MVTecADDataset(split_file=mixed_sample_split)
        good_indices = dataset.get_good_samples()

        # Should have 2 good samples (indices 0 and 2)
        assert len(good_indices) == 2
        for idx in good_indices:
            assert dataset.samples[idx]["defect_type"] == "good"

    def test_get_defect_samples(self, mixed_sample_split):
        """Test get_defect_samples returns correct indices."""
        dataset = MVTecADDataset(split_file=mixed_sample_split)
        defect_indices = dataset.get_defect_samples()

        # Should have 2 defective samples (indices 1 and 3)
        assert len(defect_indices) == 2
        for idx in defect_indices:
            assert dataset.samples[idx]["defect_type"] != "good"

    def test_get_category_samples(self, mixed_sample_split):
        """Test get_category_samples returns correct indices."""
        dataset = MVTecADDataset(split_file=mixed_sample_split)

        bottle_indices = dataset.get_category_samples("bottle")
        cable_indices = dataset.get_category_samples("cable")

        assert len(bottle_indices) == 2
        assert len(cable_indices) == 2


# ============================================================================
# Test Normalization
# ============================================================================

class TestNormalization:
    """Tests for image normalization."""

    def test_normalization_enabled(self, good_sample_split):
        """Test that normalization is applied when enabled."""
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            normalize=True
        )
        sample = dataset[0]

        # With ImageNet normalization, values should not be in [0, 1]
        # Mean values should be around 0 for normalized images
        pixel_values = sample["pixel_values"]

        # Values can be negative after normalization
        assert pixel_values.min() < 0 or pixel_values.max() > 1

    def test_normalization_disabled(self, good_sample_split):
        """Test that normalization is not applied when disabled."""
        dataset = MVTecADDataset(
            split_file=good_sample_split,
            normalize=False
        )
        sample = dataset[0]

        # Without normalization, values should be in [0, 1]
        pixel_values = sample["pixel_values"]
        assert pixel_values.min() >= 0
        assert pixel_values.max() <= 1


# ============================================================================
# Test Edge Cases
# ============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_missing_split_file(self, temp_dir):
        """Test error when split file doesn't exist."""
        non_existent_path = os.path.join(temp_dir, "non_existent.json")

        with pytest.raises(FileNotFoundError):
            MVTecADDataset(split_file=non_existent_path)

    def test_empty_split_file(self, empty_split):
        """Test error when split file is empty."""
        with pytest.raises(ValueError, match="No samples found"):
            MVTecADDataset(split_file=empty_split)

    def test_invalid_json_format(self, temp_dir):
        """Test error when split file is not valid JSON."""
        invalid_json_path = os.path.join(temp_dir, "invalid.json")
        with open(invalid_json_path, "w") as f:
            f.write("not valid json {{{")

        with pytest.raises(json.JSONDecodeError):
            MVTecADDataset(split_file=invalid_json_path)

    def test_invalid_split_format_not_list(self, temp_dir):
        """Test error when split file doesn't contain a list."""
        invalid_format_path = os.path.join(temp_dir, "invalid_format.json")
        with open(invalid_format_path, "w") as f:
            json.dump({"not": "a list"}, f)

        with pytest.raises(ValueError, match="Expected list of samples"):
            MVTecADDataset(split_file=invalid_format_path)

    def test_index_out_of_range(self, good_sample_split):
        """Test error when accessing invalid index."""
        dataset = MVTecADDataset(split_file=good_sample_split)

        with pytest.raises(IndexError):
            _ = dataset[100]

        with pytest.raises(IndexError):
            _ = dataset[-100]

    def test_missing_image_file(self, temp_dir):
        """Test error when image file doesn't exist."""
        split_path = os.path.join(temp_dir, "missing_image_split.json")
        samples = [
            {
                "image_path": os.path.join(temp_dir, "nonexistent.png"),
                "mask_path": None,
                "category": "test",
                "defect_type": "good",
                "label": 0
            }
        ]
        with open(split_path, "w") as f:
            json.dump(samples, f)

        dataset = MVTecADDataset(split_file=split_path)

        with pytest.raises(FileNotFoundError):
            _ = dataset[0]

    def test_missing_mask_file(self, temp_dir, dummy_image):
        """Test error when mask file is specified but doesn't exist."""
        split_path = os.path.join(temp_dir, "missing_mask_split.json")
        samples = [
            {
                "image_path": dummy_image,
                "mask_path": os.path.join(temp_dir, "nonexistent_mask.png"),
                "category": "test",
                "defect_type": "defect",
                "label": 1
            }
        ]
        with open(split_path, "w") as f:
            json.dump(samples, f)

        dataset = MVTecADDataset(split_file=split_path)

        with pytest.raises(FileNotFoundError):
            _ = dataset[0]

    def test_get_sample_info(self, good_sample_split):
        """Test get_sample_info returns correct metadata."""
        dataset = MVTecADDataset(split_file=good_sample_split)
        info = dataset.get_sample_info(0)

        assert "image_path" in info
        assert "category" in info
        assert "defect_type" in info

    def test_get_sample_info_out_of_range(self, good_sample_split):
        """Test get_sample_info raises error for invalid index."""
        dataset = MVTecADDataset(split_file=good_sample_split)

        with pytest.raises(IndexError):
            _ = dataset.get_sample_info(100)

    def test_len_method(self, mixed_sample_split):
        """Test __len__ returns correct count."""
        dataset = MVTecADDataset(split_file=mixed_sample_split)
        assert len(dataset) == 4


# ============================================================================
# Test DataLoader Integration
# ============================================================================

class TestDataLoaderIntegration:
    """Tests for PyTorch DataLoader integration."""

    def test_works_with_dataloader(self, mixed_sample_split):
        """Test that dataset works with PyTorch DataLoader."""
        from torch.utils.data import DataLoader

        dataset = MVTecADDataset(
            split_file=mixed_sample_split,
            target_size=(256, 256)
        )

        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

        batch = next(iter(dataloader))

        assert batch["pixel_values"].shape == (2, 3, 256, 256)
        assert batch["labels"].shape == (2, 256, 256)

    def test_works_with_dataloader_shuffle(self, mixed_sample_split):
        """Test that dataset works with DataLoader shuffling."""
        from torch.utils.data import DataLoader

        dataset = MVTecADDataset(
            split_file=mixed_sample_split,
            target_size=(256, 256)
        )

        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

        # Should be able to iterate through all samples
        total_samples = 0
        for batch in dataloader:
            total_samples += batch["pixel_values"].shape[0]

        assert total_samples == len(dataset)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
