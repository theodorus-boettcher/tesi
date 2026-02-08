"""
Loss functions for semantic segmentation.

This module provides various loss functions commonly used in semantic segmentation tasks,
including Dice loss for handling class imbalance, Focal loss for hard example mining,
and combined loss functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Union


class DiceLoss(nn.Module):
    """
    Soft Dice loss for semantic segmentation.

    Dice loss is particularly effective for handling class imbalance in segmentation
    tasks. It measures the overlap between predicted and ground truth regions.

    The Dice coefficient is defined as:
        Dice = 2 * |X ∩ Y| / (|X| + |Y|)

    And Dice loss is: 1 - Dice

    Args:
        smooth: Smoothing factor for numerical stability. Default: 1.0
        reduction: Specifies the reduction to apply to the output.
            'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> loss_fn = DiceLoss(smooth=1.0)
        >>> logits = torch.randn(4, 21, 256, 256)  # (B, C, H, W)
        >>> targets = torch.randint(0, 21, (4, 256, 256))  # (B, H, W)
        >>> loss = loss_fn(logits, targets)
    """

    def __init__(self, smooth: float = 1.0, reduction: str = 'mean') -> None:
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = 255
    ) -> torch.Tensor:
        """
        Compute the Dice loss.

        Args:
            logits: Predicted logits of shape (B, C, H, W) where C is the number of classes.
            targets: Ground truth labels of shape (B, H, W) with class indices.
            ignore_index: Index to ignore in loss computation. Default: 255

        Returns:
            Dice loss value (scalar if reduction is 'mean' or 'sum', else tensor).
        """
        num_classes = logits.shape[1]

        # Create mask for valid pixels
        valid_mask = (targets != ignore_index)

        # Apply softmax to get probabilities
        probs = F.softmax(logits, dim=1)

        # Clone targets and set ignore_index to 0 (will be masked out anyway)
        targets_safe = targets.clone()
        targets_safe[~valid_mask] = 0

        # One-hot encode targets: (B, H, W) -> (B, C, H, W)
        targets_one_hot = F.one_hot(targets_safe, num_classes)  # (B, H, W, C)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        # Expand valid_mask to match shape: (B, H, W) -> (B, 1, H, W)
        valid_mask = valid_mask.unsqueeze(1).float()

        # Apply mask
        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        # Compute Dice score per class
        dims = (0, 2, 3)  # Sum over batch, height, width
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_score

        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss


class FocalLoss(nn.Module):
    """
    Focal loss for semantic segmentation.

    Focal loss addresses class imbalance by down-weighting easy examples and focusing
    on hard negatives. It is defined as:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the probability for the true class, alpha is a weighting factor,
    and gamma is the focusing parameter.

    Args:
        alpha: Weighting factor for the rare class. Can be a float for binary classification
            or a tensor of shape (C,) for multi-class. Default: 1.0
        gamma: Focusing parameter. Higher values focus more on hard examples. Default: 2.0
        reduction: Specifies the reduction to apply to the output.
            'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
        >>> logits = torch.randn(4, 21, 256, 256)
        >>> targets = torch.randint(0, 21, (4, 256, 256))
        >>> loss = loss_fn(logits, targets)
    """

    def __init__(
        self,
        alpha: Union[float, torch.Tensor] = 1.0,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = 255
    ) -> torch.Tensor:
        """
        Compute the Focal loss.

        Args:
            logits: Predicted logits of shape (B, C, H, W) where C is the number of classes.
            targets: Ground truth labels of shape (B, H, W) with class indices.
            ignore_index: Index to ignore in loss computation. Default: 255

        Returns:
            Focal loss value (scalar if reduction is 'mean' or 'sum', else tensor).
        """
        num_classes = logits.shape[1]

        # Create mask for valid pixels
        valid_mask = (targets != ignore_index)

        # Compute softmax probabilities
        probs = F.softmax(logits, dim=1)

        # Clone targets and set ignore_index to 0
        targets_safe = targets.clone()
        targets_safe[~valid_mask] = 0

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets_safe, num_classes)  # (B, H, W, C)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        # Get probability for the true class: p_t
        p_t = (probs * targets_one_hot).sum(dim=1)  # (B, H, W)

        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** self.gamma

        # Compute cross-entropy: -log(p_t)
        ce_loss = -torch.log(p_t.clamp(min=1e-8))

        # Apply focal weight
        focal_loss = focal_weight * ce_loss

        # Apply alpha weighting if provided
        if isinstance(self.alpha, torch.Tensor):
            alpha = self.alpha.to(logits.device)
            alpha_t = alpha[targets_safe]  # (B, H, W)
            focal_loss = alpha_t * focal_loss
        else:
            focal_loss = self.alpha * focal_loss

        # Apply valid mask
        focal_loss = focal_loss * valid_mask.float()

        if self.reduction == 'mean':
            return focal_loss.sum() / valid_mask.float().sum().clamp(min=1.0)
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CombinedLoss(nn.Module):
    """
    Combined loss function for semantic segmentation.

    This class allows combining multiple loss functions with configurable weights.
    A common combination is Cross-Entropy + Dice loss, which benefits from both
    pixel-wise classification (CE) and region-based optimization (Dice).

    Args:
        losses: List of loss functions to combine.
        weights: List of weights for each loss function. Default: equal weights.

    Example:
        >>> ce_loss = nn.CrossEntropyLoss(ignore_index=255)
        >>> dice_loss = DiceLoss()
        >>> combined = CombinedLoss([ce_loss, dice_loss], weights=[1.0, 0.5])
        >>> logits = torch.randn(4, 21, 256, 256)
        >>> targets = torch.randint(0, 21, (4, 256, 256))
        >>> loss = combined(logits, targets)
    """

    def __init__(
        self,
        losses: List[nn.Module],
        weights: Optional[List[float]] = None
    ) -> None:
        super().__init__()
        self.losses = nn.ModuleList(losses)

        if weights is None:
            weights = [1.0] * len(losses)

        if len(weights) != len(losses):
            raise ValueError(
                f"Number of weights ({len(weights)}) must match "
                f"number of losses ({len(losses)})"
            )

        self.weights = weights

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = 255
    ) -> torch.Tensor:
        """
        Compute the combined loss.

        Args:
            logits: Predicted logits of shape (B, C, H, W) where C is the number of classes.
            targets: Ground truth labels of shape (B, H, W) with class indices.
            ignore_index: Index to ignore in loss computation. Default: 255

        Returns:
            Weighted sum of all loss components.
        """
        total_loss = 0.0

        for loss_fn, weight in zip(self.losses, self.weights):
            # Check if loss function accepts ignore_index parameter
            if isinstance(loss_fn, (DiceLoss, FocalLoss, CombinedLoss)):
                loss = loss_fn(logits, targets, ignore_index=ignore_index)
            elif isinstance(loss_fn, nn.CrossEntropyLoss):
                # CrossEntropyLoss has ignore_index set in constructor
                loss = loss_fn(logits, targets)
            else:
                # Try calling with ignore_index, fall back to without
                try:
                    loss = loss_fn(logits, targets, ignore_index=ignore_index)
                except TypeError:
                    loss = loss_fn(logits, targets)

            total_loss = total_loss + weight * loss

        return total_loss


class CrossEntropyWithIgnore(nn.Module):
    """
    Cross-entropy loss wrapper with consistent interface.

    This wrapper provides a consistent forward signature with other loss functions
    in this module, accepting ignore_index as a parameter.

    Args:
        weight: Manual rescaling weight for each class. Default: None
        reduction: Specifies the reduction to apply. Default: 'mean'
        label_smoothing: Label smoothing factor. Default: 0.0
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean',
        label_smoothing: float = 0.0
    ) -> None:
        super().__init__()
        self.weight = weight
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        self._loss_fn: Optional[nn.CrossEntropyLoss] = None
        self._current_ignore_index: Optional[int] = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = 255
    ) -> torch.Tensor:
        """
        Compute cross-entropy loss.

        Args:
            logits: Predicted logits of shape (B, C, H, W).
            targets: Ground truth labels of shape (B, H, W).
            ignore_index: Index to ignore in loss computation. Default: 255

        Returns:
            Cross-entropy loss value.
        """
        # Lazily create loss function with correct ignore_index
        if self._loss_fn is None or self._current_ignore_index != ignore_index:
            weight = self.weight.to(logits.device) if self.weight is not None else None
            self._loss_fn = nn.CrossEntropyLoss(
                weight=weight,
                ignore_index=ignore_index,
                reduction=self.reduction,
                label_smoothing=self.label_smoothing
            )
            self._current_ignore_index = ignore_index

        return self._loss_fn(logits, targets)


def get_loss_function(loss_config: Dict[str, Any]) -> nn.Module:
    """
    Factory function to create loss functions from configuration.

    This function creates and returns the appropriate loss function based on
    the provided configuration dictionary.

    Args:
        loss_config: Configuration dictionary with the following structure:
            - "type": Loss function type. One of "cross_entropy", "dice", "focal", "combined"
            - Additional parameters specific to each loss type.

    Returns:
        Configured loss function instance.

    Raises:
        ValueError: If an unknown loss type is specified.

    Examples:
        >>> # Cross-entropy loss
        >>> config = {"type": "cross_entropy", "label_smoothing": 0.1}
        >>> loss_fn = get_loss_function(config)

        >>> # Dice loss
        >>> config = {"type": "dice", "smooth": 1.0}
        >>> loss_fn = get_loss_function(config)

        >>> # Focal loss
        >>> config = {"type": "focal", "alpha": 0.25, "gamma": 2.0}
        >>> loss_fn = get_loss_function(config)

        >>> # Combined loss (CE + Dice)
        >>> config = {
        ...     "type": "combined",
        ...     "losses": [
        ...         {"type": "cross_entropy", "weight": 1.0},
        ...         {"type": "dice", "weight": 0.5}
        ...     ]
        ... }
        >>> loss_fn = get_loss_function(config)
    """
    loss_type = loss_config.get("type", "cross_entropy").lower()

    if loss_type == "cross_entropy":
        # Extract cross-entropy specific parameters
        weight = loss_config.get("class_weight", None)
        if weight is not None and not isinstance(weight, torch.Tensor):
            weight = torch.tensor(weight, dtype=torch.float32)

        return CrossEntropyWithIgnore(
            weight=weight,
            reduction=loss_config.get("reduction", "mean"),
            label_smoothing=loss_config.get("label_smoothing", 0.0)
        )

    elif loss_type == "dice":
        return DiceLoss(
            smooth=loss_config.get("smooth", 1.0),
            reduction=loss_config.get("reduction", "mean")
        )

    elif loss_type == "focal":
        alpha = loss_config.get("alpha", 1.0)
        if isinstance(alpha, list):
            alpha = torch.tensor(alpha, dtype=torch.float32)

        return FocalLoss(
            alpha=alpha,
            gamma=loss_config.get("gamma", 2.0),
            reduction=loss_config.get("reduction", "mean")
        )

    elif loss_type == "combined":
        # Parse the list of losses with their weights
        losses_config = loss_config.get("losses", [])

        if not losses_config:
            # Default: CE + Dice combination
            losses_config = [
                {"type": "cross_entropy", "weight": 1.0},
                {"type": "dice", "weight": 0.5}
            ]

        losses = []
        weights = []

        for loss_cfg in losses_config:
            # Extract weight from the config
            weight = loss_cfg.pop("weight", 1.0)
            weights.append(weight)

            # Recursively create the loss function
            loss_fn = get_loss_function(loss_cfg)
            losses.append(loss_fn)

            # Restore weight to config in case it's reused
            loss_cfg["weight"] = weight

        return CombinedLoss(losses=losses, weights=weights)

    else:
        raise ValueError(
            f"Unknown loss type: '{loss_type}'. "
            f"Supported types: 'cross_entropy', 'dice', 'focal', 'combined'"
        )
