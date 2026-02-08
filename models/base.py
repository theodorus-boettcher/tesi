"""
Base class for semantic segmentation models.

This module provides an abstract base class that defines the interface
for all segmentation models used in the thesis project.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class BaseSegmentationModel(ABC, nn.Module):
    """
    Abstract base class for semantic segmentation models.

    This class defines the common interface that all segmentation models
    must implement. It inherits from both ABC (Abstract Base Class) and
    nn.Module to provide both abstract method enforcement and PyTorch
    module functionality.

    Attributes:
        num_classes (int): Number of segmentation classes.
        pretrained (bool): Whether to use pretrained weights.

    Example:
        >>> class MySegmentationModel(BaseSegmentationModel):
        ...     def __init__(self, num_classes: int, pretrained: bool = True):
        ...         super().__init__(num_classes, pretrained)
        ...         # Initialize model architecture
        ...
        ...     def forward(self, pixel_values, labels=None):
        ...         # Implement forward pass
        ...         pass
        ...
        ...     def get_predictions(self, logits, target_size):
        ...         # Implement prediction conversion
        ...         pass
        ...
        ...     def load_pretrained_weights(self, weights_path=None):
        ...         # Implement weight loading
        ...         pass
        ...
        ...     @property
        ...     def name(self):
        ...         return "MySegmentationModel"
    """

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        """
        Initialize the base segmentation model.

        Args:
            num_classes (int): Number of segmentation classes (including background
                if applicable). Must be a positive integer.
            pretrained (bool, optional): Whether to load pretrained weights.
                Defaults to True. When True, the model will attempt to load
                weights from a pretrained checkpoint.

        Raises:
            ValueError: If num_classes is less than 1.
        """
        super().__init__()

        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")

        self.num_classes = num_classes
        self.pretrained = pretrained

    @abstractmethod
    def forward(
        self,
        pixel_values: Tensor,
        labels: Optional[Tensor] = None
    ) -> Dict[str, Tensor]:
        """
        Perform forward pass through the model.

        This method processes input images and optionally computes the loss
        if ground truth labels are provided.

        Args:
            pixel_values (Tensor): Input images of shape [B, C, H, W] where:
                - B is the batch size
                - C is the number of channels (typically 3 for RGB)
                - H is the image height
                - W is the image width
                The values should be normalized according to the model's
                expected input format.
            labels (Optional[Tensor], optional): Ground truth segmentation masks
                of shape [B, H, W] containing class indices for each pixel.
                Values should be in range [0, num_classes-1]. If provided,
                the loss will be computed. Defaults to None.

        Returns:
            Dict[str, Tensor]: A dictionary containing:
                - "logits" (Tensor): Raw model outputs of shape [B, num_classes, H', W']
                    where H' and W' may differ from input dimensions depending
                    on the model architecture.
                - "loss" (Optional[Tensor]): Scalar loss tensor if labels were
                    provided, otherwise None or not present in the dictionary.

        Example:
            >>> model = MySegmentationModel(num_classes=21)
            >>> images = torch.randn(4, 3, 512, 512)
            >>> labels = torch.randint(0, 21, (4, 512, 512))
            >>> output = model(images, labels)
            >>> print(output["logits"].shape)  # [4, 21, H', W']
            >>> print(output["loss"])  # scalar tensor
        """
        pass

    @abstractmethod
    def get_predictions(
        self,
        logits: Tensor,
        target_size: Tuple[int, int]
    ) -> Tensor:
        """
        Convert model logits to class predictions with proper upsampling.

        This method takes the raw model outputs and converts them to
        per-pixel class predictions, upsampling to the target size if
        necessary.

        Args:
            logits (Tensor): Raw model outputs of shape [B, num_classes, H', W']
                as returned by the forward method.
            target_size (Tuple[int, int]): Desired output size as (height, width).
                The logits will be upsampled to this size using bilinear
                interpolation before computing the argmax.

        Returns:
            Tensor: Class predictions of shape [B, H, W] where each value
                is a class index in the range [0, num_classes-1].

        Example:
            >>> model = MySegmentationModel(num_classes=21)
            >>> logits = torch.randn(4, 21, 128, 128)
            >>> predictions = model.get_predictions(logits, target_size=(512, 512))
            >>> print(predictions.shape)  # [4, 512, 512]
            >>> print(predictions.min(), predictions.max())  # 0, 20
        """
        pass

    @abstractmethod
    def load_pretrained_weights(self, weights_path: Optional[str] = None) -> None:
        """
        Load pretrained weights into the model.

        This method handles loading pretrained weights either from a
        specified path or from a default location (e.g., model hub).

        Args:
            weights_path (Optional[str], optional): Path to the weights file.
                If None, the method should attempt to load weights from a
                default source (e.g., Hugging Face Hub, torchvision models).
                Defaults to None.

        Raises:
            FileNotFoundError: If weights_path is specified but the file
                does not exist.
            RuntimeError: If the weights are incompatible with the model
                architecture.

        Example:
            >>> model = MySegmentationModel(num_classes=21, pretrained=False)
            >>> model.load_pretrained_weights("path/to/weights.pth")
            >>> # Or load from default source
            >>> model.load_pretrained_weights()
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Get the model name for logging and identification.

        This property should return a human-readable name that uniquely
        identifies the model architecture. It is used for logging,
        checkpointing, and experiment tracking.

        Returns:
            str: The model name (e.g., "DeepLabV3-ResNet101", "SegFormer-B5").

        Example:
            >>> model = MySegmentationModel(num_classes=21)
            >>> print(model.name)  # "MySegmentationModel"
        """
        pass

    def __repr__(self) -> str:
        """
        Return a string representation of the model.

        Returns:
            str: String representation including model name, number of
                classes, and pretrained status.
        """
        return (
            f"{self.__class__.__name__}("
            f"name={self.name}, "
            f"num_classes={self.num_classes}, "
            f"pretrained={self.pretrained})"
        )
