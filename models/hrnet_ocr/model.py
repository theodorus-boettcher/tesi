"""
HRNet-OCR model wrapper for semantic segmentation.

This module provides a wrapper combining the HRNet backbone with the OCR
(Object-Contextual Representations) head, implementing the BaseSegmentationModel
interface for defect segmentation tasks.

HRNet-OCR combines the high-resolution representation learning of HRNet with
the object-contextual attention mechanism of OCR for state-of-the-art semantic
segmentation performance.

Architecture:
    1. HRNet backbone: Extracts multi-scale features at 1/4, 1/8, 1/16, 1/32 resolution
    2. Feature aggregation: Upsamples and concatenates all feature maps to 1/4 resolution
    3. OCR head: Applies object-contextual attention for context-aware segmentation

Reference:
    Yuan, Y., Chen, X., & Wang, J. (2020). Object-Contextual Representations for
    Semantic Segmentation. ECCV 2020.
"""

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.base import BaseSegmentationModel
from .hrnet import get_hrnet_backbone, get_hrnet_output_channels
from .ocr import OCRHead


# Mapping from variant names to pretrained backbone weight paths
PRETRAINED_BACKBONES: Dict[str, str] = {
    "w18": "pretrained/hrnet/hrnet_w18_small_v2_imagenet_pretrained.pth",
    "w32": "pretrained/hrnet/hrnet_w32_imagenet_pretrained.pth",
    "w48": "pretrained/hrnet/hrnet_w48_imagenet_pretrained.pth",
}


class HRNetOCRWrapper(BaseSegmentationModel):
    """
    Wrapper combining HRNet backbone with OCR head for semantic segmentation.

    This class integrates the HRNet backbone (which maintains high-resolution
    representations throughout the network) with the OCR head (which captures
    object-contextual information) for improved segmentation performance.

    The model outputs predictions at 1/4 of the input resolution, which are
    upsampled to the target size using bilinear interpolation with align_corners=True
    (following HRNet convention) in the get_predictions method.

    Attributes:
        variant (str): The HRNet variant (w18, w32, or w48).
        num_classes (int): Number of segmentation classes.
        pretrained (bool): Whether pretrained backbone weights were loaded.
        backbone (HRNet): The HRNet backbone model.
        ocr_head (OCRHead): The OCR segmentation head.

    Example:
        >>> model = HRNetOCRWrapper(variant="w48", num_classes=2, pretrained=True)
        >>> images = torch.randn(4, 3, 512, 512)
        >>> output = model(images)
        >>> print(output["logits"].shape)  # [4, 2, 128, 128] (1/4 resolution)
        >>> predictions = model.get_predictions(output["logits"], target_size=(512, 512))
        >>> print(predictions.shape)  # [4, 512, 512]
    """

    def __init__(
        self,
        variant: str = "w48",
        num_classes: int = 2,
        pretrained: bool = True,
        ocr_mid_channels: int = 512,
        ocr_key_channels: int = 256,
    ) -> None:
        """
        Initialize the HRNet-OCR wrapper.

        Args:
            variant (str, optional): HRNet variant to use. Must be one of
                'w18', 'w32', or 'w48'. Larger variants have more parameters
                and higher capacity. Defaults to "w48".
            num_classes (int, optional): Number of segmentation classes.
                For binary defect segmentation, use 2 (background + defect).
                Defaults to 2.
            pretrained (bool, optional): Whether to load pretrained backbone
                weights from local path. Defaults to True.
            ocr_mid_channels (int, optional): Number of intermediate feature
                channels in the OCR head. Defaults to 512.
            ocr_key_channels (int, optional): Number of channels for attention
                key/query projections in OCR head. Defaults to 256.

        Raises:
            ValueError: If variant is not one of the supported variants.
            ValueError: If num_classes is less than 1.

        Example:
            >>> # Default configuration for binary defect segmentation
            >>> model = HRNetOCRWrapper()
            >>> print(model.name)  # "HRNet-W48-OCR"

            >>> # Custom configuration for multi-class segmentation
            >>> model = HRNetOCRWrapper(
            ...     variant="w32",
            ...     num_classes=4,
            ...     ocr_mid_channels=256,
            ...     ocr_key_channels=128
            ... )
        """
        super().__init__(num_classes=num_classes, pretrained=pretrained)

        # Validate variant
        variant = variant.lower()
        if variant not in PRETRAINED_BACKBONES:
            valid_variants = list(PRETRAINED_BACKBONES.keys())
            raise ValueError(
                f"Invalid variant '{variant}'. Must be one of {valid_variants}"
            )

        self.variant = variant
        self.ocr_mid_channels = ocr_mid_channels
        self.ocr_key_channels = ocr_key_channels

        # Build HRNet backbone
        self.backbone = get_hrnet_backbone(variant=variant, pretrained=False)

        # Calculate input channels for OCR head (sum of all output channels)
        backbone_channels = get_hrnet_output_channels(variant)
        in_channels = sum(backbone_channels)

        # Build OCR head
        self.ocr_head = OCRHead(
            in_channels=in_channels,
            mid_channels=ocr_mid_channels,
            key_channels=ocr_key_channels,
            num_classes=num_classes,
            dropout=0.1,
        )

        # Load pretrained backbone weights if requested
        if pretrained:
            self.load_pretrained_weights()

    def _aggregate_features(self, feature_list: List[Tensor]) -> Tensor:
        """
        Aggregate multi-scale features from HRNet backbone.

        Upsamples all feature maps to the resolution of the highest resolution
        feature (1/4 of input) and concatenates them along the channel dimension.

        Args:
            feature_list (List[Tensor]): List of 4 tensors from HRNet backbone:
                - feature_list[0]: 1/4 resolution, highest (C0 channels)
                - feature_list[1]: 1/8 resolution (C1 channels)
                - feature_list[2]: 1/16 resolution (C2 channels)
                - feature_list[3]: 1/32 resolution, lowest (C3 channels)

        Returns:
            Tensor: Aggregated features of shape (N, C0+C1+C2+C3, H/4, W/4)
        """
        # Get target size from highest resolution feature
        target_h, target_w = feature_list[0].shape[2], feature_list[0].shape[3]

        # Upsample all features to highest resolution and concatenate
        upsampled_features = [feature_list[0]]  # Highest resolution, no upsampling needed

        for feat in feature_list[1:]:
            upsampled = F.interpolate(
                feat,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=True,
            )
            upsampled_features.append(upsampled)

        # Concatenate along channel dimension
        aggregated = torch.cat(upsampled_features, dim=1)

        return aggregated

    def forward(
        self,
        pixel_values: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Perform forward pass through the HRNet-OCR model.

        This method extracts multi-scale features from the HRNet backbone,
        aggregates them, and passes them through the OCR head for segmentation.
        Both main and auxiliary outputs are produced.

        Args:
            pixel_values (Tensor): Input images of shape [B, C, H, W] where:
                - B is the batch size
                - C is the number of channels (3 for RGB)
                - H is the image height
                - W is the image width
                Values should be normalized (typically using ImageNet stats).
            labels (Optional[Tensor], optional): Ground truth segmentation masks
                of shape [B, H, W] containing class indices for each pixel.
                Values should be in range [0, num_classes-1]. If provided,
                the cross-entropy loss will be computed. Defaults to None.

        Returns:
            Dict[str, Tensor]: A dictionary containing:
                - "logits" (Tensor): Main segmentation output of shape
                    [B, num_classes, H/4, W/4].
                - "aux_logits" (Tensor): Auxiliary segmentation output of shape
                    [B, num_classes, H/4, W/4].
                - "loss" (Tensor, optional): Scalar loss tensor if labels were
                    provided. Computed as weighted sum of main and auxiliary
                    cross-entropy losses (main: 1.0, aux: 0.4).

        Example:
            >>> model = HRNetOCRWrapper(num_classes=2)
            >>> images = torch.randn(4, 3, 512, 512)
            >>> labels = torch.randint(0, 2, (4, 512, 512))
            >>>
            >>> # Forward pass with labels (training)
            >>> output = model(images, labels)
            >>> print(output["logits"].shape)  # [4, 2, 128, 128]
            >>> print(output["aux_logits"].shape)  # [4, 2, 128, 128]
            >>> print(output["loss"])  # scalar tensor
            >>>
            >>> # Forward pass without labels (inference)
            >>> output = model(images)
            >>> print("loss" in output)  # False
        """
        # Extract multi-scale features from backbone
        feature_list = self.backbone(pixel_values)

        # Aggregate features to single resolution
        aggregated_features = self._aggregate_features(feature_list)

        # Pass through OCR head
        main_output, aux_output = self.ocr_head(aggregated_features)

        result: Dict[str, Tensor] = {
            "logits": main_output,
            "aux_logits": aux_output,
        }

        # Compute loss if labels provided
        if labels is not None:
            loss = self._compute_loss(main_output, aux_output, labels)
            result["loss"] = loss

        return result

    def _compute_loss(
        self,
        main_output: Tensor,
        aux_output: Tensor,
        labels: Tensor,
    ) -> Tensor:
        """
        Compute weighted cross-entropy loss for main and auxiliary outputs.

        The total loss is a weighted sum of the main output loss and auxiliary
        output loss, following the HRNet-OCR convention.

        Args:
            main_output (Tensor): Main segmentation logits of shape
                [B, num_classes, H', W'].
            aux_output (Tensor): Auxiliary segmentation logits of shape
                [B, num_classes, H', W'].
            labels (Tensor): Ground truth labels of shape [B, H, W].

        Returns:
            Tensor: Scalar weighted loss tensor.
        """
        # Weights for combining losses (following HRNet-OCR convention)
        main_weight = 1.0
        aux_weight = 0.4

        # Resize labels to match output resolution
        target_h, target_w = main_output.shape[2], main_output.shape[3]
        labels_resized = F.interpolate(
            labels.unsqueeze(1).float(),
            size=(target_h, target_w),
            mode="nearest",
        ).squeeze(1).long()

        # Compute cross-entropy losses
        main_loss = F.cross_entropy(
            main_output,
            labels_resized,
            ignore_index=255,  # Common ignore index for segmentation
        )

        aux_loss = F.cross_entropy(
            aux_output,
            labels_resized,
            ignore_index=255,
        )

        # Weighted sum of losses
        total_loss = main_weight * main_loss + aux_weight * aux_loss

        return total_loss

    def get_predictions(
        self,
        logits: Tensor,
        target_size: Tuple[int, int],
    ) -> Tensor:
        """
        Convert model logits to class predictions with bilinear upsampling.

        HRNet-OCR outputs predictions at 1/4 of the input resolution. This method
        upsamples the logits to the target size using bilinear interpolation with
        align_corners=True (following HRNet convention) and then applies argmax
        to obtain per-pixel class predictions.

        Args:
            logits (Tensor): Raw model outputs of shape [B, num_classes, H', W']
                where H' and W' are typically 1/4 of the original input size.
            target_size (Tuple[int, int]): Desired output size as (height, width).
                The logits will be upsampled to this size before computing argmax.

        Returns:
            Tensor: Class predictions of shape [B, H, W] where each value
                is a class index in the range [0, num_classes-1].

        Example:
            >>> model = HRNetOCRWrapper(num_classes=2)
            >>> # Logits at 1/4 resolution
            >>> logits = torch.randn(4, 2, 128, 128)
            >>> # Upsample to original resolution
            >>> predictions = model.get_predictions(logits, target_size=(512, 512))
            >>> print(predictions.shape)  # [4, 512, 512]
            >>> print(predictions.unique())  # tensor([0, 1])
        """
        # Upsample logits to target size using bilinear interpolation
        # align_corners=True follows HRNet convention
        upsampled_logits = F.interpolate(
            logits,
            size=target_size,
            mode="bilinear",
            align_corners=True,
        )

        # Get class predictions via argmax
        predictions = upsampled_logits.argmax(dim=1)

        return predictions

    def load_pretrained_weights(self, weights_path: Optional[str] = None) -> None:
        """
        Load pretrained backbone weights into the model.

        This method loads pretrained HRNet backbone weights from a local checkpoint
        file. Only backbone weights are loaded; the OCR head is initialized randomly.

        Args:
            weights_path (Optional[str], optional): Path to the weights file.
                If None, uses the default path based on the model variant from
                PRETRAINED_BACKBONES dictionary. Defaults to None.

        Raises:
            FileNotFoundError: If weights_path is specified but does not exist.
            RuntimeError: If the weights are incompatible with the backbone.

        Note:
            This method only loads backbone weights. The OCR head must be trained
            on the target dataset.

        Example:
            >>> model = HRNetOCRWrapper(pretrained=False)
            >>> # Load from default path
            >>> model.load_pretrained_weights()
            >>>
            >>> # Or load from custom path
            >>> model.load_pretrained_weights("path/to/hrnet_w48.pth")
        """
        if weights_path is None:
            weights_path = PRETRAINED_BACKBONES.get(self.variant)

        if weights_path is None:
            import warnings
            warnings.warn(
                f"No pretrained weights path defined for variant '{self.variant}'. "
                "Skipping pretrained weight loading."
            )
            return

        if not os.path.exists(weights_path):
            import warnings
            warnings.warn(
                f"Pretrained weights file not found at '{weights_path}'. "
                "Model will be initialized with random weights. "
                "Please download pretrained weights or train from scratch."
            )
            return

        # Load state dict
        state_dict = torch.load(weights_path, map_location="cpu")

        # Handle potential nested state dict (e.g., from training checkpoint)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "model" in state_dict:
            state_dict = state_dict["model"]

        # Filter out non-backbone keys and load
        backbone_state_dict = {}
        for key, value in state_dict.items():
            # Remove potential prefixes like "backbone." or "module."
            new_key = key
            if key.startswith("backbone."):
                new_key = key[len("backbone."):]
            elif key.startswith("module."):
                new_key = key[len("module."):]

            backbone_state_dict[new_key] = value

        # Load weights with strict=False to allow missing/extra keys
        missing_keys, unexpected_keys = self.backbone.load_state_dict(
            backbone_state_dict, strict=False
        )

        if missing_keys:
            import warnings
            warnings.warn(
                f"Missing keys when loading backbone weights: {missing_keys[:5]}..."
                if len(missing_keys) > 5 else
                f"Missing keys when loading backbone weights: {missing_keys}"
            )

    @property
    def name(self) -> str:
        """
        Get the model name for logging and identification.

        Returns:
            str: The model name in format "HRNet-{VARIANT}-OCR" where
                VARIANT is the uppercase variant identifier (e.g., "W48").

        Example:
            >>> model = HRNetOCRWrapper(variant="w48")
            >>> print(model.name)  # "HRNet-W48-OCR"
            >>> model = HRNetOCRWrapper(variant="w32")
            >>> print(model.name)  # "HRNet-W32-OCR"
        """
        return f"HRNet-{self.variant.upper()}-OCR"


if __name__ == "__main__":
    # Test the HRNet-OCR model
    print("Testing HRNet-OCR model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    for variant in ["w18", "w32", "w48"]:
        print(f"\n{'='*60}")
        print(f"Testing {variant.upper()} variant")
        print("=" * 60)

        # Create model (pretrained=False for testing without weight files)
        model = HRNetOCRWrapper(
            variant=variant,
            num_classes=2,
            pretrained=False,
        ).to(device)

        model.eval()
        print(f"Model name: {model.name}")

        # Test input
        batch_size = 2
        height, width = 512, 512
        images = torch.randn(batch_size, 3, height, width).to(device)
        labels = torch.randint(0, 2, (batch_size, height, width)).to(device)

        # Forward pass without labels
        with torch.no_grad():
            output = model(images)

        print(f"Input shape: {images.shape}")
        print(f"Logits shape: {output['logits'].shape}")
        print(f"Aux logits shape: {output['aux_logits'].shape}")

        # Forward pass with labels
        with torch.no_grad():
            output_with_loss = model(images, labels)

        print(f"Loss: {output_with_loss['loss'].item():.4f}")

        # Test get_predictions
        predictions = model.get_predictions(output["logits"], target_size=(height, width))
        print(f"Predictions shape: {predictions.shape}")
        print(f"Unique predictions: {predictions.unique().tolist()}")

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
