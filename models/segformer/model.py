"""
SegFormer model wrapper for semantic segmentation.

This module provides a wrapper around Hugging Face's SegFormerForSemanticSegmentation
model, implementing the BaseSegmentationModel interface for defect segmentation tasks.

SegFormer is a simple, efficient yet powerful semantic segmentation framework
which unifies Transformers with lightweight MLP decoders. It has two main features:
1) SegFormer comprises a novel hierarchically structured Transformer encoder
   which outputs multiscale features without positional encoding.
2) SegFormer avoids complex decoders and uses a simple MLP decoder that
   aggregates information from different layers.

Reference:
    Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021).
    SegFormer: Simple and efficient design for semantic segmentation with transformers.
    Advances in Neural Information Processing Systems, 34, 12077-12090.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import SegformerForSemanticSegmentation

from models.base import BaseSegmentationModel


# Mapping from variant names to Hugging Face model identifiers
PRETRAINED_MODELS: Dict[str, str] = {
    "b0": "nvidia/mit-b0",
    "b1": "nvidia/mit-b1",
    "b2": "nvidia/mit-b2",
    "b3": "nvidia/mit-b3",
    "b4": "nvidia/mit-b4",
    "b5": "nvidia/mit-b5",
}


class SegFormerWrapper(BaseSegmentationModel):
    """
    Wrapper for Hugging Face SegFormer semantic segmentation model.

    This class wraps the SegformerForSemanticSegmentation model from Hugging Face
    transformers library, providing a consistent interface for defect segmentation
    tasks. It supports all SegFormer variants (B0-B5) with increasing model capacity.

    The SegFormer model outputs predictions at 1/4 of the input resolution,
    which are upsampled to the target size using bilinear interpolation in
    the get_predictions method.

    Attributes:
        variant (str): The SegFormer variant (b0, b1, b2, b3, b4, or b5).
        num_classes (int): Number of segmentation classes.
        pretrained (bool): Whether pretrained weights were loaded.
        model (SegformerForSemanticSegmentation): The underlying Hugging Face model.

    Example:
        >>> model = SegFormerWrapper(variant="b2", num_classes=2, pretrained=True)
        >>> images = torch.randn(4, 3, 512, 512)
        >>> output = model(images)
        >>> print(output["logits"].shape)  # [4, 2, 128, 128] (1/4 resolution)
        >>> predictions = model.get_predictions(output["logits"], target_size=(512, 512))
        >>> print(predictions.shape)  # [4, 512, 512]
    """

    def __init__(
        self,
        variant: str = "b2",
        num_classes: int = 2,
        pretrained: bool = True,
        id2label: Optional[Dict[int, str]] = None,
        label2id: Optional[Dict[str, int]] = None,
    ) -> None:
        """
        Initialize the SegFormer wrapper.

        Args:
            variant (str, optional): SegFormer variant to use. Must be one of
                'b0', 'b1', 'b2', 'b3', 'b4', or 'b5'. Larger variants have
                more parameters and higher capacity. Defaults to "b2".
            num_classes (int, optional): Number of segmentation classes.
                For binary defect segmentation, use 2 (background + defect).
                Defaults to 2.
            pretrained (bool, optional): Whether to load pretrained weights
                from Hugging Face Hub. Defaults to True.
            id2label (Optional[Dict[int, str]], optional): Mapping from class
                indices to class names. If None, defaults to defect segmentation
                labels {"0": "background", "1": "defect"}. Defaults to None.
            label2id (Optional[Dict[str, int]], optional): Mapping from class
                names to class indices. If None, defaults to defect segmentation
                labels {"background": 0, "defect": 1}. Defaults to None.

        Raises:
            ValueError: If variant is not one of the supported variants.
            ValueError: If num_classes is less than 1.

        Example:
            >>> # Default binary defect segmentation
            >>> model = SegFormerWrapper()
            >>> print(model.name)  # "SegFormer-B2"

            >>> # Custom multi-class segmentation
            >>> id2label = {0: "background", 1: "crack", 2: "spall", 3: "corrosion"}
            >>> label2id = {v: k for k, v in id2label.items()}
            >>> model = SegFormerWrapper(
            ...     variant="b3",
            ...     num_classes=4,
            ...     id2label=id2label,
            ...     label2id=label2id
            ... )
        """
        super().__init__(num_classes=num_classes, pretrained=pretrained)

        # Validate variant
        variant = variant.lower()
        if variant not in PRETRAINED_MODELS:
            valid_variants = list(PRETRAINED_MODELS.keys())
            raise ValueError(
                f"Invalid variant '{variant}'. Must be one of {valid_variants}"
            )

        self.variant = variant

        # Set default labels for defect segmentation if not provided
        if id2label is None:
            id2label = {0: "background", 1: "defect"}
        if label2id is None:
            label2id = {"background": 0, "defect": 1}

        self._id2label = id2label
        self._label2id = label2id

        # Load the model
        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                PRETRAINED_MODELS[variant],
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
        else:
            # Load config from pretrained but initialize weights randomly
            from transformers import SegformerConfig

            config = SegformerConfig.from_pretrained(
                PRETRAINED_MODELS[variant],
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
            )
            self.model = SegformerForSemanticSegmentation(config)

    def forward(
        self,
        pixel_values: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Perform forward pass through the SegFormer model.

        This method wraps the underlying Hugging Face model's forward pass,
        providing a consistent interface. The model outputs logits at 1/4
        of the input resolution.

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
                - "logits" (Tensor): Raw model outputs of shape [B, num_classes, H/4, W/4].
                    Note that SegFormer outputs at 1/4 of input resolution.
                - "loss" (Tensor): Scalar loss tensor if labels were provided.

        Example:
            >>> model = SegFormerWrapper(num_classes=2)
            >>> images = torch.randn(4, 3, 512, 512)
            >>> labels = torch.randint(0, 2, (4, 512, 512))
            >>>
            >>> # Forward pass with labels (training)
            >>> output = model(images, labels)
            >>> print(output["logits"].shape)  # [4, 2, 128, 128]
            >>> print(output["loss"])  # scalar tensor
            >>>
            >>> # Forward pass without labels (inference)
            >>> output = model(images)
            >>> print("loss" in output)  # True, but loss is None
        """
        outputs = self.model(
            pixel_values=pixel_values,
            labels=labels,
            return_dict=True,
        )

        result = {"logits": outputs.logits}

        if outputs.loss is not None:
            result["loss"] = outputs.loss

        return result

    def get_predictions(
        self,
        logits: Tensor,
        target_size: Tuple[int, int],
    ) -> Tensor:
        """
        Convert model logits to class predictions with bilinear upsampling.

        SegFormer outputs predictions at 1/4 of the input resolution. This method
        upsamples the logits to the target size using bilinear interpolation
        and then applies argmax to obtain per-pixel class predictions.

        Args:
            logits (Tensor): Raw model outputs of shape [B, num_classes, H', W']
                where H' and W' are typically 1/4 of the original input size.
            target_size (Tuple[int, int]): Desired output size as (height, width).
                The logits will be upsampled to this size before computing argmax.

        Returns:
            Tensor: Class predictions of shape [B, H, W] where each value
                is a class index in the range [0, num_classes-1].

        Example:
            >>> model = SegFormerWrapper(num_classes=2)
            >>> # Logits at 1/4 resolution
            >>> logits = torch.randn(4, 2, 128, 128)
            >>> # Upsample to original resolution
            >>> predictions = model.get_predictions(logits, target_size=(512, 512))
            >>> print(predictions.shape)  # [4, 512, 512]
            >>> print(predictions.unique())  # tensor([0, 1])
        """
        # Upsample logits to target size using bilinear interpolation
        upsampled_logits = F.interpolate(
            logits,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        # Get class predictions via argmax
        predictions = upsampled_logits.argmax(dim=1)

        return predictions

    def load_pretrained_weights(self, weights_path: Optional[str] = None) -> None:
        """
        Load pretrained weights into the model.

        This method allows loading weights from a local checkpoint file or
        reloading from the Hugging Face Hub.

        Args:
            weights_path (Optional[str], optional): Path to the weights file.
                If None, weights are loaded from Hugging Face Hub using the
                model's variant. Defaults to None.

        Raises:
            FileNotFoundError: If weights_path is specified but the file
                does not exist.
            RuntimeError: If the weights are incompatible with the model.

        Example:
            >>> model = SegFormerWrapper(pretrained=False)
            >>> # Load from local checkpoint
            >>> model.load_pretrained_weights("checkpoints/segformer_b2.pth")
            >>>
            >>> # Or reload from Hugging Face Hub
            >>> model.load_pretrained_weights()
        """
        if weights_path is not None:
            # Load from local checkpoint
            state_dict = torch.load(weights_path, map_location="cpu")
            self.model.load_state_dict(state_dict, strict=False)
        else:
            # Reload from Hugging Face Hub
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                PRETRAINED_MODELS[self.variant],
                num_labels=self.num_classes,
                id2label=self._id2label,
                label2id=self._label2id,
                ignore_mismatched_sizes=True,
            )

    @property
    def name(self) -> str:
        """
        Get the model name for logging and identification.

        Returns:
            str: The model name in format "SegFormer-{VARIANT}" where
                VARIANT is the uppercase variant identifier (e.g., "B2").

        Example:
            >>> model = SegFormerWrapper(variant="b2")
            >>> print(model.name)  # "SegFormer-B2"
            >>> model = SegFormerWrapper(variant="b5")
            >>> print(model.name)  # "SegFormer-B5"
        """
        return f"SegFormer-{self.variant.upper()}"
