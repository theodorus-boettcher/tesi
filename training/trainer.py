"""
Unified Trainer class for segmentation model training.

This module provides a Trainer class that handles the complete training loop
for segmentation models, including mixed precision training, gradient accumulation,
checkpointing, early stopping, and learning rate scheduling.
"""

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF
from torch.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.metrics import compute_metrics
from models.base import BaseSegmentationModel
from training.logger import Logger


class Trainer:
    """
    Unified trainer for segmentation models.

    This class provides a complete training pipeline that works with any model
    inheriting from BaseSegmentationModel (e.g., SegFormer or HRNet+OCR).

    Features:
        - Mixed precision training (AMP) for faster training and reduced memory
        - Gradient accumulation for effective larger batch sizes
        - Checkpointing (best model and periodic saves)
        - Early stopping based on validation metric
        - Learning rate scheduling
        - Progress bar with tqdm
        - Comprehensive logging via Logger class

    Attributes:
        model: The segmentation model to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizer: Optimizer for model parameters.
        scheduler: Learning rate scheduler (optional).
        loss_fn: Loss function for training.
        device: Device to run training on.
        output_dir: Directory for saving checkpoints and logs.
        experiment_name: Name of the experiment for logging.
        max_epochs: Maximum number of training epochs.
        eval_interval: Evaluate every N epochs.
        save_interval: Save checkpoint every N epochs.
        early_stopping_patience: Epochs to wait before early stopping.
        gradient_accumulation_steps: Steps to accumulate gradients.
        mixed_precision: Whether to use mixed precision training.

    Example:
        >>> model = SegFormerModel(num_classes=2)
        >>> trainer = Trainer(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     optimizer=optimizer,
        ...     scheduler=scheduler,
        ...     loss_fn=loss_fn,
        ...     device="cuda",
        ...     output_dir="experiments",
        ...     experiment_name="segformer_mvtec",
        ...     max_epochs=100,
        ...     mixed_precision=True
        ... )
        >>> trainer.train()
    """

    def __init__(
        self,
        model: BaseSegmentationModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler],
        loss_fn: Callable,
        device: Union[str, torch.device],
        output_dir: str,
        experiment_name: str,
        max_epochs: int = 100,
        eval_interval: int = 1,
        save_interval: int = 10,
        early_stopping_patience: int = 20,
        gradient_accumulation_steps: int = 1,
        mixed_precision: bool = True
    ) -> None:
        """
        Initialize the Trainer.

        Args:
            model: Segmentation model inheriting from BaseSegmentationModel.
            train_loader: DataLoader for training data. Should yield
                (images, labels) tuples.
            val_loader: DataLoader for validation data. Should yield
                (images, labels) tuples.
            optimizer: PyTorch optimizer for model parameters.
            scheduler: Learning rate scheduler. Can be None if no scheduling
                is desired.
            loss_fn: Loss function that takes (predictions, labels) and returns
                a scalar loss tensor.
            device: Device to run training on ('cuda', 'cpu', or torch.device).
            output_dir: Base directory for saving experiment outputs.
            experiment_name: Name of the experiment. Used for creating
                subdirectory in output_dir.
            max_epochs: Maximum number of training epochs. Default: 100.
            eval_interval: Run validation every N epochs. Default: 1.
            save_interval: Save periodic checkpoint every N epochs. Default: 10.
            early_stopping_patience: Number of epochs to wait for improvement
                before early stopping. Set to 0 to disable. Default: 20.
            gradient_accumulation_steps: Number of steps to accumulate
                gradients before updating. Default: 1 (no accumulation).
            mixed_precision: Whether to use automatic mixed precision (AMP).
                Recommended for faster training on compatible GPUs. Default: True.

        Raises:
            ValueError: If max_epochs < 1 or gradient_accumulation_steps < 1.
            TypeError: If model is not a BaseSegmentationModel.
        """
        # Validate inputs
        if not isinstance(model, BaseSegmentationModel):
            raise TypeError(
                f"model must be a BaseSegmentationModel, got {type(model).__name__}"
            )
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
        if gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {gradient_accumulation_steps}"
            )

        # Store parameters
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = torch.device(device) if isinstance(device, str) else device
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        self.max_epochs = max_epochs
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.early_stopping_patience = early_stopping_patience
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.mixed_precision = mixed_precision

        # Create experiment directory
        self.experiment_dir = self.output_dir / experiment_name
        self.checkpoint_dir = self.experiment_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Initialize logger
        log_file = self.experiment_dir / "training.log"
        self.logger = Logger(str(log_file))

        # Initialize mixed precision scaler
        self.scaler = GradScaler("cuda") if mixed_precision and self.device.type == "cuda" else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        # Move model to device
        self.model = self.model.to(self.device)

        # Log configuration
        self._log_config()

    def _log_config(self) -> None:
        """Log training configuration at the start of training."""
        config = {
            "model_name": self.model.name,
            "num_classes": self.model.num_classes,
            "device": str(self.device),
            "max_epochs": self.max_epochs,
            "eval_interval": self.eval_interval,
            "save_interval": self.save_interval,
            "early_stopping_patience": self.early_stopping_patience,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "mixed_precision": self.mixed_precision,
            "train_batch_size": self.train_loader.batch_size,
            "val_batch_size": self.val_loader.batch_size,
            "train_samples": len(self.train_loader.dataset),
            "val_samples": len(self.val_loader.dataset),
            "optimizer": self.optimizer.__class__.__name__,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "scheduler": self.scheduler.__class__.__name__ if self.scheduler else "None",
            "loss_fn": self.loss_fn.__class__.__name__ if hasattr(self.loss_fn, "__class__") else str(self.loss_fn),
            "experiment_dir": str(self.experiment_dir),
        }
        self.logger.log_config(config)

    def train(self) -> Dict[str, Any]:
        """
        Run the complete training loop.

        This method executes the main training loop, including:
            - Training epochs with gradient accumulation
            - Periodic validation
            - Checkpoint saving (best and periodic)
            - Early stopping
            - Learning rate scheduling

        Returns:
            Dict[str, Any]: Dictionary containing training results:
                - 'best_metric': Best validation IoU achieved
                - 'best_epoch': Epoch where best metric was achieved
                - 'final_epoch': Last epoch completed
                - 'early_stopped': Whether training was stopped early
                - 'total_time': Total training time in seconds

        Raises:
            RuntimeError: If training encounters an unrecoverable error.
        """
        self.logger.info("=" * 60)
        self.logger.info("STARTING TRAINING")
        self.logger.info("=" * 60)

        start_time = time.time()
        early_stopped = False

        try:
            for epoch in range(self.current_epoch, self.max_epochs):
                self.current_epoch = epoch

                # Training epoch
                train_metrics = self._train_epoch()

                # Validation
                val_metrics = {}
                if (epoch + 1) % self.eval_interval == 0:
                    val_metrics = self._validate()

                    # Log metrics
                    self._log_metrics(epoch + 1, train_metrics, val_metrics)

                    # Check for improvement
                    current_metric = val_metrics.get("iou", val_metrics.get("iou_defect", 0.0))
                    if current_metric > self.best_metric:
                        self.best_metric = current_metric
                        self.best_epoch = epoch + 1
                        self.epochs_without_improvement = 0

                        # Save best model
                        self._save_checkpoint("best_model.pth")
                        self.logger.info(
                            f"New best model! IoU: {self.best_metric:.4f} at epoch {self.best_epoch}"
                        )
                    else:
                        self.epochs_without_improvement += 1

                    # Early stopping check
                    if (
                        self.early_stopping_patience > 0
                        and self.epochs_without_improvement >= self.early_stopping_patience
                    ):
                        self.logger.warning(
                            f"Early stopping triggered after {self.epochs_without_improvement} "
                            f"epochs without improvement"
                        )
                        early_stopped = True
                        break
                else:
                    # Log training metrics only
                    self.logger.info(
                        f"Epoch {epoch + 1:4d} | Train Loss: {train_metrics.get('loss', 0.0):.4f}"
                    )

                # Periodic checkpoint
                if (epoch + 1) % self.save_interval == 0:
                    self._save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pth")

                # Update learning rate scheduler
                if self.scheduler is not None:
                    if hasattr(self.scheduler, "step"):
                        # Some schedulers need metrics (e.g., ReduceLROnPlateau)
                        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            metric_for_scheduler = val_metrics.get(
                                "loss", train_metrics.get("loss", 0.0)
                            )
                            self.scheduler.step(metric_for_scheduler)
                        else:
                            self.scheduler.step()

                    # Log current learning rate
                    current_lr = self.optimizer.param_groups[0]["lr"]
                    self.logger.info(f"Current learning rate: {current_lr:.2e}")

        except KeyboardInterrupt:
            self.logger.warning("Training interrupted by user")
            self._save_checkpoint("interrupted_checkpoint.pth")

        except Exception as e:
            self.logger.error(f"Training failed with error: {str(e)}")
            self._save_checkpoint("error_checkpoint.pth")
            raise RuntimeError(f"Training failed: {str(e)}") from e

        # Training completed
        total_time = time.time() - start_time
        self.logger.info("=" * 60)
        self.logger.info("TRAINING COMPLETED")
        self.logger.info("=" * 60)
        self.logger.info(f"Total training time: {total_time / 3600:.2f} hours")
        self.logger.info(f"Best IoU: {self.best_metric:.4f} at epoch {self.best_epoch}")
        self.logger.info(f"Final epoch: {self.current_epoch + 1}")

        # Save final checkpoint
        self._save_checkpoint("final_model.pth")

        return {
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "final_epoch": self.current_epoch + 1,
            "early_stopped": early_stopped,
            "total_time": total_time,
        }

    def _train_epoch(self) -> Dict[str, float]:
        """
        Execute a single training epoch.

        This method handles:
            - Iterating through the training data
            - Forward pass with optional mixed precision
            - Backward pass with gradient accumulation
            - Progress bar updates

        Returns:
            Dict[str, float]: Dictionary containing training metrics:
                - 'loss': Average training loss for the epoch
                - 'lr': Current learning rate
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        # Progress bar
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}/{self.max_epochs}",
            leave=True,
            dynamic_ncols=True,
        )

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            # Handle different batch formats
            if isinstance(batch, dict):
                images = batch["pixel_values"].to(self.device)
                labels = batch["labels"].to(self.device)
            else:
                images, labels = batch
                images = images.to(self.device)
                labels = labels.to(self.device)

            # Forward pass with optional mixed precision
            if self.mixed_precision and self.scaler is not None:
                with autocast("cuda"):
                    outputs = self.model(images)
                    logits = outputs["logits"] if isinstance(outputs, dict) else outputs
                    # Upsample logits to match label resolution
                    if logits.shape[2:] != labels.shape[1:]:
                        logits = TF.interpolate(logits, size=labels.shape[1:], mode="bilinear", align_corners=False)
                    loss = self.loss_fn(logits, labels)
                    # Add auxiliary loss if available (e.g., HRNet+OCR)
                    if isinstance(outputs, dict) and "aux_logits" in outputs:
                        aux_logits = outputs["aux_logits"]
                        if aux_logits.shape[2:] != labels.shape[1:]:
                            aux_logits = TF.interpolate(aux_logits, size=labels.shape[1:], mode="bilinear", align_corners=False)
                        loss = loss + 0.4 * TF.cross_entropy(aux_logits, labels)

                    # Scale loss for gradient accumulation
                    loss = loss / self.gradient_accumulation_steps

                # Backward pass with scaled gradients
                self.scaler.scale(loss).backward()

                # Optimizer step with gradient accumulation
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.global_step += 1

            else:
                # Standard forward pass
                outputs = self.model(images)
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs
                # Upsample logits to match label resolution
                if logits.shape[2:] != labels.shape[1:]:
                    logits = TF.interpolate(logits, size=labels.shape[1:], mode="bilinear", align_corners=False)
                loss = self.loss_fn(logits, labels)
                # Add auxiliary loss if available (e.g., HRNet+OCR)
                if isinstance(outputs, dict) and "aux_logits" in outputs:
                    aux_logits = outputs["aux_logits"]
                    if aux_logits.shape[2:] != labels.shape[1:]:
                        aux_logits = TF.interpolate(aux_logits, size=labels.shape[1:], mode="bilinear", align_corners=False)
                    loss = loss + 0.4 * TF.cross_entropy(aux_logits, labels)

                # Scale loss for gradient accumulation
                loss = loss / self.gradient_accumulation_steps

                # Backward pass
                loss.backward()

                # Optimizer step with gradient accumulation
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

            # Track loss (unscaled)
            batch_loss = loss.item() * self.gradient_accumulation_steps
            total_loss += batch_loss
            num_batches += 1

            # Update progress bar
            pbar.set_postfix(
                {
                    "loss": f"{batch_loss:.4f}",
                    "avg_loss": f"{total_loss / num_batches:.4f}",
                }
            )

        # Handle remaining gradients if batches don't divide evenly
        if len(self.train_loader) % self.gradient_accumulation_steps != 0:
            if self.mixed_precision and self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()
            self.global_step += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        current_lr = self.optimizer.param_groups[0]["lr"]

        return {"loss": avg_loss, "lr": current_lr}

    def _validate(self) -> Dict[str, float]:
        """
        Run validation on the validation set.

        This method handles:
            - Iterating through validation data
            - Computing predictions
            - Calculating metrics using compute_metrics
            - Progress bar updates

        Returns:
            Dict[str, float]: Dictionary containing validation metrics:
                - 'loss': Average validation loss
                - 'iou': IoU for defect class (or mean_iou)
                - 'dice': Dice coefficient
                - 'precision': Precision for defect class
                - 'recall': Recall for defect class
                - 'f1': F1 score
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        all_predictions = []
        all_labels = []

        # Progress bar
        pbar = tqdm(
            self.val_loader,
            desc="Validating",
            leave=False,
            dynamic_ncols=True,
        )

        with torch.no_grad():
            for batch in pbar:
                # Handle different batch formats
                if isinstance(batch, dict):
                    images = batch["pixel_values"].to(self.device)
                    labels = batch["labels"].to(self.device)
                else:
                    images, labels = batch
                    images = images.to(self.device)
                    labels = labels.to(self.device)

                # Forward pass with optional mixed precision
                if self.mixed_precision and self.scaler is not None:
                    with autocast("cuda"):
                        outputs = self.model(images)
                        logits = outputs["logits"] if isinstance(outputs, dict) else outputs
                        # Upsample logits to match label resolution
                        logits_for_loss = logits
                        if logits_for_loss.shape[2:] != labels.shape[1:]:
                            logits_for_loss = TF.interpolate(logits_for_loss, size=labels.shape[1:], mode="bilinear", align_corners=False)
                        loss = self.loss_fn(logits_for_loss, labels)
                else:
                    outputs = self.model(images)
                    logits = outputs["logits"] if isinstance(outputs, dict) else outputs
                    # Upsample logits to match label resolution
                    logits_for_loss = logits
                    if logits_for_loss.shape[2:] != labels.shape[1:]:
                        logits_for_loss = TF.interpolate(logits_for_loss, size=labels.shape[1:], mode="bilinear", align_corners=False)
                    loss = self.loss_fn(logits_for_loss, labels)

                # Track loss
                total_loss += loss.item()
                num_batches += 1

                # Get predictions
                target_size = (labels.shape[1], labels.shape[2])
                predictions = self.model.get_predictions(logits, target_size)

                # Store for metric computation
                all_predictions.append(predictions.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

                # Update progress bar
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Compute metrics
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        metrics = compute_metrics(all_predictions, all_labels)

        # Add loss to metrics
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        metrics["loss"] = avg_loss

        # Add iou alias for compatibility
        metrics["iou"] = metrics.get("iou_defect", metrics.get("mean_iou", 0.0))

        return metrics

    def _save_checkpoint(self, filename: str) -> None:
        """
        Save model checkpoint to disk.

        The checkpoint includes:
            - Model state dict
            - Optimizer state dict
            - Scheduler state dict (if available)
            - Scaler state dict (if using mixed precision)
            - Training state (epoch, best metric, etc.)

        Args:
            filename: Name of the checkpoint file (e.g., 'best_model.pth').

        Raises:
            IOError: If checkpoint cannot be saved.
        """
        checkpoint_path = self.checkpoint_dir / filename

        try:
            checkpoint = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch": self.current_epoch,
                "global_step": self.global_step,
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
                "epochs_without_improvement": self.epochs_without_improvement,
                "model_name": self.model.name,
                "num_classes": self.model.num_classes,
            }

            # Add scheduler state if available
            if self.scheduler is not None:
                checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

            # Add scaler state if using mixed precision
            if self.scaler is not None:
                checkpoint["scaler_state_dict"] = self.scaler.state_dict()

            torch.save(checkpoint, checkpoint_path)
            self.logger.info(f"Saved checkpoint: {checkpoint_path}")

        except IOError as e:
            self.logger.error(f"Failed to save checkpoint: {str(e)}")
            raise

    def _load_checkpoint(self, path: str) -> None:
        """
        Load model checkpoint from disk.

        This method restores:
            - Model weights
            - Optimizer state
            - Scheduler state (if available)
            - Scaler state (if available)
            - Training state (epoch, best metric, etc.)

        Args:
            path: Path to the checkpoint file.

        Raises:
            FileNotFoundError: If checkpoint file does not exist.
            RuntimeError: If checkpoint is incompatible with current model.
        """
        checkpoint_path = Path(path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        try:
            self.logger.info(f"Loading checkpoint: {checkpoint_path}")

            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # Load model state
            self.model.load_state_dict(checkpoint["model_state_dict"])

            # Load optimizer state
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # Load scheduler state if available
            if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            # Load scaler state if available
            if self.scaler is not None and "scaler_state_dict" in checkpoint:
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

            # Restore training state
            self.current_epoch = checkpoint.get("epoch", 0) + 1  # Resume from next epoch
            self.global_step = checkpoint.get("global_step", 0)
            self.best_metric = checkpoint.get("best_metric", 0.0)
            self.best_epoch = checkpoint.get("best_epoch", 0)
            self.epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)

            self.logger.info(
                f"Resumed from epoch {self.current_epoch}, "
                f"best IoU: {self.best_metric:.4f} at epoch {self.best_epoch}"
            )

        except RuntimeError as e:
            self.logger.error(f"Failed to load checkpoint: {str(e)}")
            raise RuntimeError(f"Checkpoint incompatible with current model: {str(e)}") from e

    def _log_metrics(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float]
    ) -> None:
        """
        Log training and validation metrics.

        This method delegates to the Logger class for consistent
        formatting and CSV output.

        Args:
            epoch: Current epoch number (1-indexed).
            train_metrics: Dictionary containing training metrics.
                Expected keys: 'loss', 'lr'.
            val_metrics: Dictionary containing validation metrics.
                Expected keys: 'loss', 'iou', 'dice', 'precision', 'recall', 'f1'.
        """
        # Prepare metrics for logger
        # Map from compute_metrics output to logger expected format
        formatted_val_metrics = {
            "loss": val_metrics.get("loss", 0.0),
            "iou": val_metrics.get("iou", val_metrics.get("iou_defect", 0.0)),
            "dice": val_metrics.get("dice", 0.0),
            "precision": val_metrics.get("precision", 0.0),
            "recall": val_metrics.get("recall", 0.0),
            "f1": val_metrics.get("f1", 0.0),
        }

        self.logger.log_metrics(epoch, train_metrics, formatted_val_metrics)
