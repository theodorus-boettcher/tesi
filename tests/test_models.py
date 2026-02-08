"""
Unit tests for SegFormer and HRNet-OCR models.

This module provides comprehensive tests for the model wrappers,
including forward pass, get_predictions, output shapes, and device handling.
"""

import os
import sys
from pathlib import Path
from typing import Tuple
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.base import BaseSegmentationModel


# ============================================================================
# Fixtures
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


@pytest.fixture
def device():
    """Get the available device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def cpu_device():
    """Always return CPU device."""
    return torch.device("cpu")


# ============================================================================
# Mock Model for Testing Base Interface
# ============================================================================

class MockSegmentationModel(BaseSegmentationModel):
    """A mock segmentation model for testing the base interface."""

    def __init__(self, num_classes: int = 2, pretrained: bool = False):
        super().__init__(num_classes=num_classes, pretrained=pretrained)
        self.conv = nn.Conv2d(3, num_classes, kernel_size=1)

    def forward(self, pixel_values, labels=None):
        logits = self.conv(pixel_values)
        result = {"logits": logits}
        if labels is not None:
            # Simple dummy loss
            result["loss"] = torch.tensor(0.5)
        return result

    def get_predictions(self, logits, target_size):
        upsampled = nn.functional.interpolate(
            logits, size=target_size, mode="bilinear", align_corners=False
        )
        return upsampled.argmax(dim=1)

    def load_pretrained_weights(self, weights_path=None):
        pass

    @property
    def name(self):
        return "MockModel"


# ============================================================================
# Test Base Segmentation Model Interface
# ============================================================================

class TestBaseSegmentationModel:
    """Tests for the base segmentation model interface."""

    def test_mock_model_creation(self):
        """Test that mock model can be created."""
        model = MockSegmentationModel(num_classes=2)
        assert model.num_classes == 2
        assert model.pretrained == False

    def test_invalid_num_classes(self):
        """Test that invalid num_classes raises ValueError."""
        with pytest.raises(ValueError):
            MockSegmentationModel(num_classes=0)

        with pytest.raises(ValueError):
            MockSegmentationModel(num_classes=-1)

    def test_model_repr(self):
        """Test model string representation."""
        model = MockSegmentationModel(num_classes=2)
        repr_str = repr(model)
        assert "MockModel" in repr_str
        assert "num_classes=2" in repr_str


# ============================================================================
# Test SegFormer
# ============================================================================

class TestSegFormerWrapper:
    """Tests for SegFormer model wrapper."""

    @pytest.fixture
    def segformer_model(self):
        """Create a SegFormer model for testing."""
        # Import here to avoid issues if transformers not installed
        try:
            from models.segformer.model import SegFormerWrapper
            # Use smallest variant and non-pretrained for faster tests
            model = SegFormerWrapper(
                variant="b0",
                num_classes=2,
                pretrained=False
            )
            return model
        except ImportError:
            pytest.skip("transformers library not installed")

    def test_segformer_creation(self, segformer_model):
        """Test that SegFormer model can be created."""
        assert segformer_model is not None
        assert segformer_model.num_classes == 2
        assert segformer_model.variant == "b0"

    def test_segformer_name_property(self, segformer_model):
        """Test that name property returns correct value."""
        assert segformer_model.name == "SegFormer-B0"

    def test_segformer_forward_pass(self, segformer_model, dummy_images):
        """Test SegFormer forward pass with dummy data."""
        segformer_model.eval()
        with torch.no_grad():
            output = segformer_model(dummy_images)

        assert "logits" in output
        assert isinstance(output["logits"], torch.Tensor)
        # SegFormer outputs at 1/4 resolution
        assert output["logits"].shape[0] == dummy_images.shape[0]
        assert output["logits"].shape[1] == 2  # num_classes

    def test_segformer_forward_with_labels(self, segformer_model, dummy_images, dummy_labels):
        """Test SegFormer forward pass with labels computes loss."""
        segformer_model.eval()
        with torch.no_grad():
            output = segformer_model(dummy_images, labels=dummy_labels)

        assert "logits" in output
        assert "loss" in output
        assert output["loss"].dim() == 0  # Scalar loss

    def test_segformer_output_shapes(self, segformer_model, dummy_images):
        """Test that SegFormer outputs have correct shapes."""
        batch_size = dummy_images.shape[0]
        input_h, input_w = dummy_images.shape[2], dummy_images.shape[3]

        segformer_model.eval()
        with torch.no_grad():
            output = segformer_model(dummy_images)

        logits = output["logits"]
        # SegFormer outputs at 1/4 resolution
        expected_h, expected_w = input_h // 4, input_w // 4
        assert logits.shape == (batch_size, 2, expected_h, expected_w)

    def test_segformer_get_predictions(self, segformer_model, dummy_images):
        """Test get_predictions method."""
        target_size = (dummy_images.shape[2], dummy_images.shape[3])

        segformer_model.eval()
        with torch.no_grad():
            output = segformer_model(dummy_images)
            predictions = segformer_model.get_predictions(output["logits"], target_size)

        assert predictions.shape == (dummy_images.shape[0], *target_size)
        assert predictions.dtype == torch.int64
        # Predictions should be class indices (0 or 1 for binary)
        assert torch.all((predictions >= 0) & (predictions < 2))

    def test_segformer_invalid_variant(self):
        """Test that invalid variant raises ValueError."""
        try:
            from models.segformer.model import SegFormerWrapper
            with pytest.raises(ValueError):
                SegFormerWrapper(variant="invalid", num_classes=2)
        except ImportError:
            pytest.skip("transformers library not installed")

    def test_segformer_move_to_device(self, segformer_model, device, dummy_images):
        """Test that model can be moved to different devices."""
        segformer_model = segformer_model.to(device)
        dummy_images_device = dummy_images.to(device)

        segformer_model.eval()
        with torch.no_grad():
            output = segformer_model(dummy_images_device)

        assert output["logits"].device.type == device.type

    def test_segformer_cpu_to_cpu(self, segformer_model, cpu_device, dummy_images):
        """Test model works on CPU."""
        segformer_model = segformer_model.to(cpu_device)
        dummy_images_cpu = dummy_images.to(cpu_device)

        segformer_model.eval()
        with torch.no_grad():
            output = segformer_model(dummy_images_cpu)

        assert output["logits"].device.type == "cpu"


# ============================================================================
# Test HRNet-OCR
# ============================================================================

class TestHRNetOCRWrapper:
    """Tests for HRNet-OCR model wrapper."""

    @pytest.fixture
    def hrnet_ocr_model(self):
        """Create an HRNet-OCR model for testing."""
        try:
            from models.hrnet_ocr.model import HRNetOCRWrapper
            # Use smallest variant and non-pretrained for faster tests
            model = HRNetOCRWrapper(
                variant="w18",
                num_classes=2,
                pretrained=False,
                ocr_mid_channels=256,
                ocr_key_channels=128,
            )
            return model
        except ImportError as e:
            pytest.skip(f"HRNet-OCR dependencies not available: {e}")

    def test_hrnet_ocr_creation(self, hrnet_ocr_model):
        """Test that HRNet-OCR model can be created."""
        assert hrnet_ocr_model is not None
        assert hrnet_ocr_model.num_classes == 2
        assert hrnet_ocr_model.variant == "w18"

    def test_hrnet_ocr_name_property(self, hrnet_ocr_model):
        """Test that name property returns correct value."""
        assert hrnet_ocr_model.name == "HRNet-W18-OCR"

    def test_hrnet_ocr_forward_pass(self, hrnet_ocr_model, dummy_images):
        """Test HRNet-OCR forward pass with dummy data."""
        hrnet_ocr_model.eval()
        with torch.no_grad():
            output = hrnet_ocr_model(dummy_images)

        assert "logits" in output
        assert "aux_logits" in output
        assert isinstance(output["logits"], torch.Tensor)
        assert isinstance(output["aux_logits"], torch.Tensor)

    def test_hrnet_ocr_forward_with_labels(self, hrnet_ocr_model, dummy_images, dummy_labels):
        """Test HRNet-OCR forward pass with labels computes loss."""
        hrnet_ocr_model.eval()
        with torch.no_grad():
            output = hrnet_ocr_model(dummy_images, labels=dummy_labels)

        assert "logits" in output
        assert "aux_logits" in output
        assert "loss" in output
        assert output["loss"].dim() == 0  # Scalar loss

    def test_hrnet_ocr_output_shapes(self, hrnet_ocr_model, dummy_images):
        """Test that HRNet-OCR outputs have correct shapes."""
        batch_size = dummy_images.shape[0]
        input_h, input_w = dummy_images.shape[2], dummy_images.shape[3]

        hrnet_ocr_model.eval()
        with torch.no_grad():
            output = hrnet_ocr_model(dummy_images)

        logits = output["logits"]
        aux_logits = output["aux_logits"]

        # HRNet-OCR outputs at 1/4 resolution
        expected_h, expected_w = input_h // 4, input_w // 4
        assert logits.shape == (batch_size, 2, expected_h, expected_w)
        assert aux_logits.shape == (batch_size, 2, expected_h, expected_w)

    def test_hrnet_ocr_get_predictions(self, hrnet_ocr_model, dummy_images):
        """Test get_predictions method."""
        target_size = (dummy_images.shape[2], dummy_images.shape[3])

        hrnet_ocr_model.eval()
        with torch.no_grad():
            output = hrnet_ocr_model(dummy_images)
            predictions = hrnet_ocr_model.get_predictions(output["logits"], target_size)

        assert predictions.shape == (dummy_images.shape[0], *target_size)
        assert predictions.dtype == torch.int64
        # Predictions should be class indices (0 or 1 for binary)
        assert torch.all((predictions >= 0) & (predictions < 2))

    def test_hrnet_ocr_invalid_variant(self):
        """Test that invalid variant raises ValueError."""
        try:
            from models.hrnet_ocr.model import HRNetOCRWrapper
            with pytest.raises(ValueError):
                HRNetOCRWrapper(variant="invalid", num_classes=2)
        except ImportError:
            pytest.skip("HRNet-OCR dependencies not available")

    def test_hrnet_ocr_move_to_device(self, hrnet_ocr_model, device, dummy_images):
        """Test that model can be moved to different devices."""
        hrnet_ocr_model = hrnet_ocr_model.to(device)
        dummy_images_device = dummy_images.to(device)

        hrnet_ocr_model.eval()
        with torch.no_grad():
            output = hrnet_ocr_model(dummy_images_device)

        assert output["logits"].device.type == device.type
        assert output["aux_logits"].device.type == device.type

    def test_hrnet_ocr_cpu_to_cpu(self, hrnet_ocr_model, cpu_device, dummy_images):
        """Test model works on CPU."""
        hrnet_ocr_model = hrnet_ocr_model.to(cpu_device)
        dummy_images_cpu = dummy_images.to(cpu_device)

        hrnet_ocr_model.eval()
        with torch.no_grad():
            output = hrnet_ocr_model(dummy_images_cpu)

        assert output["logits"].device.type == "cpu"


# ============================================================================
# Test get_predictions Method Detailed
# ============================================================================

class TestGetPredictionsMethod:
    """Detailed tests for get_predictions method across models."""

    def test_predictions_upsample_correctly(self):
        """Test that predictions are upsampled to target size."""
        model = MockSegmentationModel(num_classes=2)

        # Create small logits
        logits = torch.randn(2, 2, 32, 32)
        target_size = (256, 256)

        predictions = model.get_predictions(logits, target_size)

        assert predictions.shape == (2, 256, 256)

    def test_predictions_are_class_indices(self):
        """Test that predictions are valid class indices."""
        model = MockSegmentationModel(num_classes=5)
        model.conv = nn.Conv2d(3, 5, kernel_size=1)

        images = torch.randn(2, 3, 64, 64)
        model.eval()
        with torch.no_grad():
            output = model(images)
            predictions = model.get_predictions(output["logits"], (64, 64))

        assert torch.all(predictions >= 0)
        assert torch.all(predictions < 5)

    def test_predictions_dtype(self):
        """Test that predictions have correct dtype."""
        model = MockSegmentationModel(num_classes=2)

        logits = torch.randn(2, 2, 32, 32)
        predictions = model.get_predictions(logits, (128, 128))

        assert predictions.dtype == torch.int64


# ============================================================================
# Test Device Handling
# ============================================================================

class TestDeviceHandling:
    """Tests for device handling (CPU/CUDA)."""

    def test_mock_model_on_cpu(self, cpu_device, dummy_images):
        """Test mock model works on CPU."""
        model = MockSegmentationModel(num_classes=2).to(cpu_device)
        images = dummy_images.to(cpu_device)

        model.eval()
        with torch.no_grad():
            output = model(images)

        assert output["logits"].device.type == "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_mock_model_on_cuda(self, dummy_images):
        """Test mock model works on CUDA."""
        device = torch.device("cuda")
        model = MockSegmentationModel(num_classes=2).to(device)
        images = dummy_images.to(device)

        model.eval()
        with torch.no_grad():
            output = model(images)

        assert output["logits"].device.type == "cuda"

    def test_model_device_mismatch_raises_error(self, cpu_device, dummy_images):
        """Test that device mismatch raises appropriate error."""
        model = MockSegmentationModel(num_classes=2).to(cpu_device)

        if torch.cuda.is_available():
            images_cuda = dummy_images.to("cuda")
            with pytest.raises(RuntimeError):
                model(images_cuda)


# ============================================================================
# Test Training vs Eval Mode
# ============================================================================

class TestTrainingVsEvalMode:
    """Tests for training vs evaluation mode behavior."""

    def test_model_train_mode(self, dummy_images, dummy_labels):
        """Test model in training mode."""
        model = MockSegmentationModel(num_classes=2)
        model.train()

        assert model.training == True

        output = model(dummy_images, labels=dummy_labels)
        assert "loss" in output

    def test_model_eval_mode(self, dummy_images):
        """Test model in evaluation mode."""
        model = MockSegmentationModel(num_classes=2)
        model.eval()

        assert model.training == False

        with torch.no_grad():
            output = model(dummy_images)
        assert "logits" in output


# ============================================================================
# Test Batch Size Handling
# ============================================================================

class TestBatchSizeHandling:
    """Tests for different batch sizes."""

    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
    def test_different_batch_sizes(self, batch_size):
        """Test model handles different batch sizes."""
        model = MockSegmentationModel(num_classes=2)
        images = torch.randn(batch_size, 3, 64, 64)

        model.eval()
        with torch.no_grad():
            output = model(images)

        assert output["logits"].shape[0] == batch_size

    def test_single_image_batch(self):
        """Test model handles single image batch."""
        model = MockSegmentationModel(num_classes=2)
        images = torch.randn(1, 3, 64, 64)

        model.eval()
        with torch.no_grad():
            output = model(images)

        assert output["logits"].shape[0] == 1


# ============================================================================
# Test Input Size Handling
# ============================================================================

class TestInputSizeHandling:
    """Tests for different input sizes."""

    @pytest.mark.parametrize("size", [(64, 64), (128, 128), (256, 256), (512, 512)])
    def test_different_input_sizes(self, size):
        """Test model handles different input sizes."""
        model = MockSegmentationModel(num_classes=2)
        images = torch.randn(2, 3, size[0], size[1])

        model.eval()
        with torch.no_grad():
            output = model(images)

        # Output should have same spatial dimensions as input for MockModel
        assert output["logits"].shape[2] == size[0]
        assert output["logits"].shape[3] == size[1]

    def test_non_square_input(self):
        """Test model handles non-square inputs."""
        model = MockSegmentationModel(num_classes=2)
        images = torch.randn(2, 3, 128, 256)

        model.eval()
        with torch.no_grad():
            output = model(images)

        assert output["logits"].shape[2] == 128
        assert output["logits"].shape[3] == 256


# ============================================================================
# Test Multi-class Segmentation
# ============================================================================

class TestMultiClassSegmentation:
    """Tests for multi-class segmentation scenarios."""

    @pytest.mark.parametrize("num_classes", [2, 5, 10, 21])
    def test_different_num_classes(self, num_classes):
        """Test model handles different number of classes."""
        model = MockSegmentationModel(num_classes=num_classes)
        model.conv = nn.Conv2d(3, num_classes, kernel_size=1)

        images = torch.randn(2, 3, 64, 64)

        model.eval()
        with torch.no_grad():
            output = model(images)

        assert output["logits"].shape[1] == num_classes


# ============================================================================
# Test Memory Efficiency
# ============================================================================

class TestMemoryEfficiency:
    """Tests related to memory efficiency."""

    def test_no_grad_reduces_memory(self, dummy_images):
        """Test that torch.no_grad() is respected."""
        model = MockSegmentationModel(num_classes=2)
        model.eval()

        with torch.no_grad():
            output = model(dummy_images)
            # Gradients should not be computed
            assert not output["logits"].requires_grad


# ============================================================================
# Integration Test
# ============================================================================

class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_inference_pipeline(self, dummy_images):
        """Test complete inference pipeline."""
        model = MockSegmentationModel(num_classes=2)
        model.eval()

        # Forward pass
        with torch.no_grad():
            output = model(dummy_images)

        # Get predictions
        target_size = (dummy_images.shape[2], dummy_images.shape[3])
        predictions = model.get_predictions(output["logits"], target_size)

        # Verify outputs
        assert predictions.shape == (dummy_images.shape[0], *target_size)
        assert predictions.dtype == torch.int64
        assert torch.all((predictions >= 0) & (predictions < 2))

    def test_full_training_step(self, dummy_images, dummy_labels):
        """Test complete training step."""
        model = MockSegmentationModel(num_classes=2)
        model.train()

        # Forward pass with labels
        output = model(dummy_images, labels=dummy_labels)

        # Verify loss exists and is valid
        assert "loss" in output
        assert not torch.isnan(output["loss"])
        assert not torch.isinf(output["loss"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
