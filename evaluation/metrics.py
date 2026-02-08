"""
Metrics computation for binary defect segmentation.

This module provides functions and classes for evaluating binary segmentation
models, with a focus on defect detection in MVTec AD dataset.
"""

import numpy as np
from typing import Dict, List, Optional, Union
from collections import defaultdict


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 2,
    ignore_index: int = 255
) -> Dict[str, float]:
    """
    Compute segmentation metrics for binary defect segmentation.

    Args:
        predictions: Predicted segmentation mask of shape (H, W) or (N, H, W).
                    Values should be class indices (0 for background, 1 for defect).
        labels: Ground truth segmentation mask of same shape as predictions.
        num_classes: Number of classes (default: 2 for binary segmentation).
        ignore_index: Label value to ignore in metric computation (default: 255).

    Returns:
        Dictionary containing computed metrics:
            - 'iou_defect': IoU for defect class (class=1)
            - 'iou_background': IoU for background class (class=0)
            - 'mean_iou': Mean IoU across all classes
            - 'dice': Dice coefficient for defect class
            - 'precision': Precision for defect class
            - 'recall': Recall for defect class
            - 'f1': F1 score for defect class
            - 'accuracy': Overall pixel accuracy

    Example:
        >>> pred = np.array([[0, 1], [1, 1]])
        >>> label = np.array([[0, 1], [0, 1]])
        >>> metrics = compute_metrics(pred, label)
        >>> print(f"Defect IoU: {metrics['iou_defect']:.4f}")
    """
    # Flatten arrays for easier computation
    predictions = predictions.flatten()
    labels = labels.flatten()

    # Create mask for valid pixels (ignore specified index)
    valid_mask = labels != ignore_index
    predictions = predictions[valid_mask]
    labels = labels[valid_mask]

    # Handle empty case
    if len(labels) == 0:
        return {
            'iou_defect': 0.0,
            'iou_background': 0.0,
            'mean_iou': 0.0,
            'dice': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'accuracy': 0.0
        }

    # Compute confusion matrix elements for defect class (class=1)
    pred_defect = predictions == 1
    label_defect = labels == 1

    tp = np.sum(pred_defect & label_defect).astype(np.float64)
    fp = np.sum(pred_defect & ~label_defect).astype(np.float64)
    fn = np.sum(~pred_defect & label_defect).astype(np.float64)
    tn = np.sum(~pred_defect & ~label_defect).astype(np.float64)

    # Compute metrics for defect class
    # IoU = TP / (TP + FP + FN)
    iou_defect = tp / (tp + fp + fn + 1e-10)

    # IoU for background class
    iou_background = tn / (tn + fp + fn + 1e-10)

    # Mean IoU
    mean_iou = (iou_defect + iou_background) / 2.0

    # Dice = 2*TP / (2*TP + FP + FN)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-10)

    # Precision = TP / (TP + FP)
    precision = tp / (tp + fp + 1e-10)

    # Recall = TP / (TP + FN)
    recall = tp / (tp + fn + 1e-10)

    # F1 = 2 * (Precision * Recall) / (Precision + Recall)
    f1 = (2 * precision * recall) / (precision + recall + 1e-10)

    # Accuracy = (TP + TN) / (TP + TN + FP + FN)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)

    return {
        'iou_defect': float(iou_defect),
        'iou_background': float(iou_background),
        'mean_iou': float(mean_iou),
        'dice': float(dice),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'accuracy': float(accuracy)
    }


def compute_metrics_per_category(
    predictions: Dict[str, np.ndarray],
    labels: Dict[str, np.ndarray],
    categories: List[str],
    num_classes: int = 2,
    ignore_index: int = 255
) -> Dict[str, Dict[str, float]]:
    """
    Compute segmentation metrics broken down by MVTec AD category.

    Args:
        predictions: Dictionary mapping category names to predicted masks.
                    Each mask can be of shape (H, W) or (N, H, W).
        labels: Dictionary mapping category names to ground truth masks.
        categories: List of category names to evaluate.
        num_classes: Number of classes (default: 2 for binary segmentation).
        ignore_index: Label value to ignore in metric computation (default: 255).

    Returns:
        Dictionary mapping category names to their respective metrics dictionaries.
        Also includes 'overall' key with aggregated metrics across all categories.

    Example:
        >>> categories = ['bottle', 'cable', 'capsule']
        >>> predictions = {'bottle': pred_bottle, 'cable': pred_cable, 'capsule': pred_capsule}
        >>> labels = {'bottle': label_bottle, 'cable': label_cable, 'capsule': label_capsule}
        >>> metrics = compute_metrics_per_category(predictions, labels, categories)
        >>> for cat, cat_metrics in metrics.items():
        ...     print(f"{cat}: IoU={cat_metrics['iou_defect']:.4f}")
    """
    results = {}

    # Compute metrics for each category
    for category in categories:
        if category in predictions and category in labels:
            cat_metrics = compute_metrics(
                predictions[category],
                labels[category],
                num_classes=num_classes,
                ignore_index=ignore_index
            )
            results[category] = cat_metrics
        else:
            # Category not found, return zeros
            results[category] = {
                'iou_defect': 0.0,
                'iou_background': 0.0,
                'mean_iou': 0.0,
                'dice': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'accuracy': 0.0
            }

    # Compute overall metrics by aggregating all predictions and labels
    all_predictions = []
    all_labels = []

    for category in categories:
        if category in predictions and category in labels:
            all_predictions.append(predictions[category].flatten())
            all_labels.append(labels[category].flatten())

    if all_predictions:
        combined_predictions = np.concatenate(all_predictions)
        combined_labels = np.concatenate(all_labels)
        results['overall'] = compute_metrics(
            combined_predictions,
            combined_labels,
            num_classes=num_classes,
            ignore_index=ignore_index
        )
    else:
        results['overall'] = {
            'iou_defect': 0.0,
            'iou_background': 0.0,
            'mean_iou': 0.0,
            'dice': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'accuracy': 0.0
        }

    return results


class ConfusionMatrix:
    """
    Confusion matrix accumulator for binary segmentation evaluation.

    Accumulates predictions over multiple batches and computes
    TP, FP, TN, FN statistics for evaluation.

    Attributes:
        num_classes: Number of classes (default: 2).
        ignore_index: Label value to ignore (default: 255).
        tp: True positives count.
        fp: False positives count.
        tn: True negatives count.
        fn: False negatives count.

    Example:
        >>> cm = ConfusionMatrix(num_classes=2)
        >>> for batch_pred, batch_label in dataloader:
        ...     cm.update(batch_pred, batch_label)
        >>> metrics = cm.compute()
        >>> print(cm)
    """

    def __init__(
        self,
        num_classes: int = 2,
        ignore_index: int = 255
    ) -> None:
        """
        Initialize confusion matrix.

        Args:
            num_classes: Number of classes (default: 2 for binary segmentation).
            ignore_index: Label value to ignore in computation (default: 255).
        """
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        """Reset all accumulated statistics to zero."""
        self.tp = 0.0
        self.fp = 0.0
        self.tn = 0.0
        self.fn = 0.0
        self._matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> None:
        """
        Update confusion matrix with a batch of predictions.

        Args:
            predictions: Predicted segmentation mask of shape (H, W) or (N, H, W).
                        Values should be class indices.
            labels: Ground truth segmentation mask of same shape as predictions.
        """
        # Flatten arrays
        predictions = predictions.flatten()
        labels = labels.flatten()

        # Create mask for valid pixels
        valid_mask = labels != self.ignore_index
        predictions = predictions[valid_mask]
        labels = labels[valid_mask]

        if len(labels) == 0:
            return

        # Compute confusion matrix elements for defect class (class=1)
        pred_defect = predictions == 1
        label_defect = labels == 1

        self.tp += np.sum(pred_defect & label_defect)
        self.fp += np.sum(pred_defect & ~label_defect)
        self.fn += np.sum(~pred_defect & label_defect)
        self.tn += np.sum(~pred_defect & ~label_defect)

        # Update full confusion matrix
        for pred_class in range(self.num_classes):
            for true_class in range(self.num_classes):
                self._matrix[true_class, pred_class] += np.sum(
                    (predictions == pred_class) & (labels == true_class)
                )

    def compute(self) -> Dict[str, float]:
        """
        Compute metrics from accumulated statistics.

        Returns:
            Dictionary containing computed metrics:
                - 'tp': True positives
                - 'fp': False positives
                - 'tn': True negatives
                - 'fn': False negatives
                - 'iou_defect': IoU for defect class
                - 'iou_background': IoU for background class
                - 'mean_iou': Mean IoU
                - 'dice': Dice coefficient for defect class
                - 'precision': Precision for defect class
                - 'recall': Recall for defect class
                - 'f1': F1 score for defect class
                - 'accuracy': Overall pixel accuracy
        """
        tp, fp, tn, fn = self.tp, self.fp, self.tn, self.fn

        # IoU for defect class
        iou_defect = tp / (tp + fp + fn + 1e-10)

        # IoU for background class
        iou_background = tn / (tn + fp + fn + 1e-10)

        # Mean IoU
        mean_iou = (iou_defect + iou_background) / 2.0

        # Dice coefficient
        dice = (2 * tp) / (2 * tp + fp + fn + 1e-10)

        # Precision
        precision = tp / (tp + fp + 1e-10)

        # Recall
        recall = tp / (tp + fn + 1e-10)

        # F1 score
        f1 = (2 * precision * recall) / (precision + recall + 1e-10)

        # Accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)

        return {
            'tp': float(tp),
            'fp': float(fp),
            'tn': float(tn),
            'fn': float(fn),
            'iou_defect': float(iou_defect),
            'iou_background': float(iou_background),
            'mean_iou': float(mean_iou),
            'dice': float(dice),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'accuracy': float(accuracy)
        }

    def get_matrix(self) -> np.ndarray:
        """
        Get the full confusion matrix.

        Returns:
            Confusion matrix of shape (num_classes, num_classes).
            Rows represent true classes, columns represent predicted classes.
        """
        return self._matrix.copy()

    def pretty_print(self) -> str:
        """
        Generate a formatted string representation of the confusion matrix.

        Returns:
            Formatted string with confusion matrix and metrics.
        """
        metrics = self.compute()
        matrix = self.get_matrix()

        lines = []
        lines.append("=" * 60)
        lines.append("CONFUSION MATRIX - Binary Defect Segmentation")
        lines.append("=" * 60)
        lines.append("")

        # Matrix header
        lines.append("                    Predicted")
        lines.append("                 Background  Defect")
        lines.append("           +------------+------------+")

        # Matrix rows
        lines.append(f"True  Bkg  |{matrix[0, 0]:>10}  |{matrix[0, 1]:>10}  |")
        lines.append("           +------------+------------+")
        lines.append(f"      Def  |{matrix[1, 0]:>10}  |{matrix[1, 1]:>10}  |")
        lines.append("           +------------+------------+")
        lines.append("")

        # Statistics
        lines.append("-" * 60)
        lines.append("STATISTICS")
        lines.append("-" * 60)
        lines.append(f"  True Positives  (TP): {metrics['tp']:>12.0f}")
        lines.append(f"  False Positives (FP): {metrics['fp']:>12.0f}")
        lines.append(f"  True Negatives  (TN): {metrics['tn']:>12.0f}")
        lines.append(f"  False Negatives (FN): {metrics['fn']:>12.0f}")
        lines.append("")

        # Metrics
        lines.append("-" * 60)
        lines.append("METRICS")
        lines.append("-" * 60)
        lines.append(f"  IoU (Defect):      {metrics['iou_defect']:>8.4f}")
        lines.append(f"  IoU (Background):  {metrics['iou_background']:>8.4f}")
        lines.append(f"  Mean IoU:          {metrics['mean_iou']:>8.4f}")
        lines.append(f"  Dice Coefficient:  {metrics['dice']:>8.4f}")
        lines.append(f"  Precision:         {metrics['precision']:>8.4f}")
        lines.append(f"  Recall:            {metrics['recall']:>8.4f}")
        lines.append(f"  F1 Score:          {metrics['f1']:>8.4f}")
        lines.append(f"  Pixel Accuracy:    {metrics['accuracy']:>8.4f}")
        lines.append("=" * 60)

        return "\n".join(lines)

    def __str__(self) -> str:
        """String representation using pretty print."""
        return self.pretty_print()

    def __repr__(self) -> str:
        """Repr showing class state."""
        metrics = self.compute()
        return (
            f"ConfusionMatrix(num_classes={self.num_classes}, "
            f"tp={metrics['tp']:.0f}, fp={metrics['fp']:.0f}, "
            f"tn={metrics['tn']:.0f}, fn={metrics['fn']:.0f}, "
            f"iou_defect={metrics['iou_defect']:.4f})"
        )
