"""
Shared pytest fixtures for all test modules.

This module provides common fixtures that can be reused across different
test files, including temporary directories, device handling, and common
tensor shapes used in testing.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
from PIL import Image

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================================
# Temporary Directory Fixtures
# ============================================================================

@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# ============================================================================
# Image and Mask Fixtures
# ============================================================================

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


# ============================================================================
# Device Fixtures
# ============================================================================

@pytest.fixture
def device():
    """Get the available device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def cpu_device():
    """Always return CPU device."""
    return torch.device("cpu")


# ============================================================================
# Tensor Fixtures
# ============================================================================

@pytest.fixture
def dummy_images() -> torch.Tensor:
    """Create dummy input images of shape [B, 3, H, W]."""
    batch_size = 2
    height, width = 256, 256
    return torch.randn(batch_size, 3, height, width)


@pytest.fixture
def dummy_images_512() -> torch.Tensor:
    """Create dummy input images of shape [B, 3, 512, 512]."""
    batch_size = 2
    return torch.randn(batch_size, 3, 512, 512)


@pytest.fixture
def dummy_labels() -> torch.Tensor:
    """Create dummy segmentation labels of shape [B, H, W]."""
    batch_size = 2
    height, width = 256, 256
    return torch.randint(0, 2, (batch_size, height, width))


@pytest.fixture
def dummy_labels_512() -> torch.Tensor:
    """Create dummy segmentation labels of shape [B, 512, 512]."""
    batch_size = 2
    return torch.randint(0, 2, (batch_size, 512, 512))


# ============================================================================
# Transform Fixtures
# ============================================================================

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
