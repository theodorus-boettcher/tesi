#!/usr/bin/env python
"""
Main training script for defect segmentation models.

This script provides a command-line interface for training semantic segmentation
models (SegFormer or HRNet+OCR) on the MVTec AD dataset. It supports:
- YAML configuration files for experiment settings
- Checkpoint resumption for interrupted training
- Reproducible experiments via random seed control
- Automatic device selection (CUDA/CPU)

Usage:
    python scripts/train.py --config configs/segformer_b2.yaml
    python scripts/train.py --config configs/hrnet_w48.yaml --resume checkpoints/best_model.pth
    python scripts/train.py --config configs/experiment.yaml --device cpu --seed 123

Example config file (YAML):
    model:
      type: segformer  # or hrnet_ocr
      variant: b2      # b0-b5 for segformer, w18/w32/w48 for hrnet
      num_classes: 2
      pretrained: true

    data:
      train_split: splits/train.json
      val_split: splits/val.json
      batch_size: 8
      num_workers: 4
      target_size: [512, 512]

    training:
      max_epochs: 100
      optimizer:
        type: adamw
        lr: 0.0001
        weight_decay: 0.01
      scheduler:
        type: cosine
        T_max: 100
      loss:
        type: combined
        losses:
          - {type: cross_entropy, weight: 1.0}
          - {type: dice, weight: 0.5}

    experiment:
      name: segformer_b2_mvtec
      output_dir: experiments
"""

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    MultiStepLR,
    ReduceLROnPlateau,
    StepLR,
)
from torch.utils.data import DataLoader

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from data.mvtec_dataset import MVTecADDataset
from models.segformer.model import SegFormerWrapper
from models.hrnet_ocr.model import HRNetOCRWrapper
from training.losses import get_loss_function
from training.trainer import Trainer


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments containing:
            - config: Path to YAML configuration file (required)
            - resume: Path to checkpoint for resuming training (optional)
            - device: Device to use ('cuda' or 'cpu')
            - seed: Random seed for reproducibility
    """
    parser = argparse.ArgumentParser(
        description="Train segmentation models for defect detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    Train a new model:
        python scripts/train.py --config configs/segformer_b2.yaml

    Resume training from checkpoint:
        python scripts/train.py --config configs/segformer_b2.yaml --resume experiments/exp1/checkpoints/best_model.pth

    Train on CPU with custom seed:
        python scripts/train.py --config configs/segformer_b2.yaml --device cpu --seed 123
        """,
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to use for training (default: cuda if available, else cpu)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load and validate configuration from YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dict[str, Any]: Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the config file is not valid YAML.
        ValueError: If required configuration keys are missing.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info(f"Loading configuration from: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Configuration file is empty: {config_path}")

    # Validate required sections
    required_sections = ["model", "data", "training", "experiment"]
    missing_sections = [s for s in required_sections if s not in config]

    if missing_sections:
        raise ValueError(
            f"Missing required configuration sections: {missing_sections}"
        )

    # Validate model configuration
    validate_model_config(config["model"])

    # Validate data configuration
    validate_data_config(config["data"])

    # Validate training configuration
    validate_training_config(config["training"])

    # Validate experiment configuration
    validate_experiment_config(config["experiment"])

    return config


def validate_model_config(model_config: Dict[str, Any]) -> None:
    """
    Validate model configuration.

    Args:
        model_config: Model configuration dictionary.

    Raises:
        ValueError: If model configuration is invalid.
    """
    model_type = model_config.get("type", "").lower()

    if model_type not in ["segformer", "hrnet_ocr", "hrnet-ocr"]:
        raise ValueError(
            f"Invalid model type: '{model_type}'. "
            f"Supported types: 'segformer', 'hrnet_ocr'"
        )

    if model_type == "segformer":
        variant = model_config.get("variant", "b2").lower()
        valid_variants = ["b0", "b1", "b2", "b3", "b4", "b5"]
        if variant not in valid_variants:
            raise ValueError(
                f"Invalid SegFormer variant: '{variant}'. "
                f"Valid variants: {valid_variants}"
            )
    else:  # hrnet_ocr
        variant = model_config.get("variant", "w48").lower()
        valid_variants = ["w18", "w32", "w48"]
        if variant not in valid_variants:
            raise ValueError(
                f"Invalid HRNet variant: '{variant}'. "
                f"Valid variants: {valid_variants}"
            )

    num_classes = model_config.get("num_classes", 2)
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")


def validate_data_config(data_config: Dict[str, Any]) -> None:
    """
    Validate data configuration.

    Args:
        data_config: Data configuration dictionary.

    Raises:
        ValueError: If data configuration is invalid.
    """
    if "train_split" not in data_config:
        raise ValueError("Missing required data configuration: 'train_split'")

    if "val_split" not in data_config:
        raise ValueError("Missing required data configuration: 'val_split'")

    batch_size = data_config.get("batch_size", 8)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")


def validate_training_config(training_config: Dict[str, Any]) -> None:
    """
    Validate training configuration.

    Args:
        training_config: Training configuration dictionary.

    Raises:
        ValueError: If training configuration is invalid.
    """
    max_epochs = training_config.get("max_epochs", 100)
    if max_epochs < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")

    if "optimizer" not in training_config:
        raise ValueError("Missing required training configuration: 'optimizer'")

    optimizer_config = training_config["optimizer"]
    optimizer_type = optimizer_config.get("type", "adamw").lower()

    if optimizer_type not in ["sgd", "adam", "adamw"]:
        raise ValueError(
            f"Invalid optimizer type: '{optimizer_type}'. "
            f"Supported types: 'sgd', 'adam', 'adamw'"
        )


def validate_experiment_config(experiment_config: Dict[str, Any]) -> None:
    """
    Validate experiment configuration.

    Args:
        experiment_config: Experiment configuration dictionary.

    Raises:
        ValueError: If experiment configuration is invalid.
    """
    if "name" not in experiment_config:
        raise ValueError("Missing required experiment configuration: 'name'")

    if "output_dir" not in experiment_config:
        raise ValueError("Missing required experiment configuration: 'output_dir'")


def set_random_seeds(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Sets seeds for:
    - Python's random module
    - NumPy's random number generator
    - PyTorch's random number generators (CPU and CUDA)

    Also configures PyTorch for deterministic operations where possible.

    Args:
        seed: Random seed value.
    """
    logger.info(f"Setting random seed: {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Enable deterministic algorithms (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_arg: Optional[str]) -> torch.device:
    """
    Determine the device to use for training.

    Args:
        device_arg: Device argument from command line ('cuda', 'cpu', or None).

    Returns:
        torch.device: Device to use for training.
    """
    if device_arg is not None:
        device = torch.device(device_arg)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Using device: {device}")

    if device.type == "cuda":
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
        logger.info(
            f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )

    return device


def create_dataloaders(
    data_config: Dict[str, Any],
) -> tuple:
    """
    Create training and validation dataloaders.

    Args:
        data_config: Data configuration dictionary containing:
            - train_split: Path to training split JSON file
            - val_split: Path to validation split JSON file
            - batch_size: Batch size for dataloaders
            - num_workers: Number of dataloader workers (optional)
            - target_size: Target image size as [height, width] (optional)

    Returns:
        Tuple of (train_dataloader, val_dataloader).

    Raises:
        FileNotFoundError: If split files do not exist.
    """
    train_split = data_config["train_split"]
    val_split = data_config["val_split"]
    batch_size = data_config.get("batch_size", 8)
    num_workers = data_config.get("num_workers", 4)
    target_size = data_config.get("target_size", [512, 512])

    # Convert target_size to tuple
    if isinstance(target_size, list):
        target_size = tuple(target_size)

    logger.info(f"Creating training dataset from: {train_split}")
    train_dataset = MVTecADDataset(
        split_file=train_split,
        transform=None,  # TODO: Add augmentation support
        target_size=target_size,
        normalize=True,
    )
    logger.info(f"Training samples: {len(train_dataset)}")

    logger.info(f"Creating validation dataset from: {val_split}")
    val_dataset = MVTecADDataset(
        split_file=val_split,
        transform=None,
        target_size=target_size,
        normalize=True,
    )
    logger.info(f"Validation samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


def build_model(
    model_config: Dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    """
    Build the segmentation model based on configuration.

    Args:
        model_config: Model configuration dictionary containing:
            - type: Model type ('segformer' or 'hrnet_ocr')
            - variant: Model variant
            - num_classes: Number of segmentation classes
            - pretrained: Whether to load pretrained weights

    Returns:
        Configured model instance moved to the specified device.

    Raises:
        ValueError: If model type is not supported.
    """
    model_type = model_config.get("type", "segformer").lower()
    variant = model_config.get("variant", "b2" if model_type == "segformer" else "w48")
    num_classes = model_config.get("num_classes", 2)
    pretrained = model_config.get("pretrained", True)

    logger.info(f"Building model: {model_type} ({variant})")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Pretrained: {pretrained}")

    if model_type == "segformer":
        model = SegFormerWrapper(
            variant=variant,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    elif model_type in ["hrnet_ocr", "hrnet-ocr"]:
        # Get additional HRNet-OCR specific parameters
        ocr_mid_channels = model_config.get("ocr_mid_channels", 512)
        ocr_key_channels = model_config.get("ocr_key_channels", 256)

        model = HRNetOCRWrapper(
            variant=variant,
            num_classes=num_classes,
            pretrained=pretrained,
            ocr_mid_channels=ocr_mid_channels,
            ocr_key_channels=ocr_key_channels,
        )
    else:
        raise ValueError(
            f"Unsupported model type: '{model_type}'. "
            f"Supported types: 'segformer', 'hrnet_ocr'"
        )

    logger.info(f"Model name: {model.name}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    return model


def create_optimizer(
    model: torch.nn.Module,
    optimizer_config: Dict[str, Any],
) -> torch.optim.Optimizer:
    """
    Create the optimizer based on configuration.

    Args:
        model: The model whose parameters will be optimized.
        optimizer_config: Optimizer configuration dictionary containing:
            - type: Optimizer type ('sgd', 'adam', 'adamw')
            - lr: Learning rate
            - weight_decay: Weight decay (optional)
            - momentum: Momentum for SGD (optional)
            - betas: Betas for Adam/AdamW (optional)

    Returns:
        Configured optimizer instance.

    Raises:
        ValueError: If optimizer type is not supported.
    """
    optimizer_type = optimizer_config.get("type", "adamw").lower()
    lr = optimizer_config.get("lr", 1e-4)
    weight_decay = optimizer_config.get("weight_decay", 0.01)

    logger.info(f"Creating optimizer: {optimizer_type}")
    logger.info(f"Learning rate: {lr}")
    logger.info(f"Weight decay: {weight_decay}")

    if optimizer_type == "sgd":
        momentum = optimizer_config.get("momentum", 0.9)
        nesterov = optimizer_config.get("nesterov", True)
        optimizer = SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
    elif optimizer_type == "adam":
        betas = optimizer_config.get("betas", (0.9, 0.999))
        if isinstance(betas, list):
            betas = tuple(betas)
        optimizer = Adam(
            model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
    elif optimizer_type == "adamw":
        betas = optimizer_config.get("betas", (0.9, 0.999))
        if isinstance(betas, list):
            betas = tuple(betas)
        optimizer = AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
    else:
        raise ValueError(
            f"Unsupported optimizer type: '{optimizer_type}'. "
            f"Supported types: 'sgd', 'adam', 'adamw'"
        )

    return optimizer


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_config: Optional[Dict[str, Any]],
    max_epochs: int,
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """
    Create the learning rate scheduler based on configuration.

    Args:
        optimizer: The optimizer to schedule.
        scheduler_config: Scheduler configuration dictionary containing:
            - type: Scheduler type ('step', 'multistep', 'cosine', 'plateau')
            - Additional parameters specific to each scheduler type.
        max_epochs: Maximum number of training epochs (used for cosine annealing).

    Returns:
        Configured scheduler instance, or None if no scheduler is configured.

    Raises:
        ValueError: If scheduler type is not supported.
    """
    if scheduler_config is None:
        logger.info("No learning rate scheduler configured")
        return None

    scheduler_type = scheduler_config.get("type", "cosine").lower()
    logger.info(f"Creating scheduler: {scheduler_type}")

    if scheduler_type == "step":
        step_size = scheduler_config.get("step_size", 30)
        gamma = scheduler_config.get("gamma", 0.1)
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
        logger.info(f"Step scheduler: step_size={step_size}, gamma={gamma}")

    elif scheduler_type == "multistep":
        milestones = scheduler_config.get("milestones", [30, 60, 90])
        gamma = scheduler_config.get("gamma", 0.1)
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
        logger.info(f"MultiStep scheduler: milestones={milestones}, gamma={gamma}")

    elif scheduler_type == "cosine":
        T_max = scheduler_config.get("T_max", max_epochs)
        eta_min = scheduler_config.get("eta_min", 0)
        scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        logger.info(f"Cosine scheduler: T_max={T_max}, eta_min={eta_min}")

    elif scheduler_type == "plateau":
        mode = scheduler_config.get("mode", "min")
        factor = scheduler_config.get("factor", 0.1)
        patience = scheduler_config.get("patience", 10)
        scheduler = ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )
        logger.info(
            f"Plateau scheduler: mode={mode}, factor={factor}, patience={patience}"
        )

    else:
        raise ValueError(
            f"Unsupported scheduler type: '{scheduler_type}'. "
            f"Supported types: 'step', 'multistep', 'cosine', 'plateau'"
        )

    return scheduler


def create_loss_function(
    loss_config: Optional[Dict[str, Any]],
) -> torch.nn.Module:
    """
    Create the loss function based on configuration.

    Args:
        loss_config: Loss configuration dictionary containing:
            - type: Loss type ('cross_entropy', 'dice', 'focal', 'combined')
            - Additional parameters specific to each loss type.

    Returns:
        Configured loss function instance.
    """
    if loss_config is None:
        # Default to cross-entropy loss
        loss_config = {"type": "cross_entropy"}

    logger.info(f"Creating loss function: {loss_config.get('type', 'cross_entropy')}")

    loss_fn = get_loss_function(loss_config)

    return loss_fn


def main() -> None:
    """
    Main training function.

    This function orchestrates the complete training workflow:
    1. Parse command-line arguments
    2. Load configuration from YAML
    3. Set random seeds for reproducibility
    4. Select device (CUDA/CPU)
    5. Create dataloaders
    6. Build model
    7. Create optimizer and scheduler
    8. Create loss function
    9. Create Trainer
    10. Run training
    11. Save final results
    """
    # Parse arguments
    args = parse_args()

    logger.info("=" * 60)
    logger.info("DEFECT SEGMENTATION TRAINING")
    logger.info("=" * 60)

    try:
        # Load configuration
        config = load_config(args.config)

        # Set random seeds
        set_random_seeds(args.seed)

        # Get device
        device = get_device(args.device)

        # Create dataloaders
        logger.info("-" * 60)
        logger.info("Creating dataloaders...")
        train_loader, val_loader = create_dataloaders(config["data"])

        # Build model
        logger.info("-" * 60)
        logger.info("Building model...")
        model = build_model(config["model"], device)

        # Create optimizer
        logger.info("-" * 60)
        logger.info("Creating optimizer...")
        optimizer = create_optimizer(model, config["training"]["optimizer"])

        # Create scheduler
        max_epochs = config["training"].get("max_epochs", 100)
        scheduler = create_scheduler(
            optimizer,
            config["training"].get("scheduler"),
            max_epochs,
        )

        # Create loss function
        logger.info("-" * 60)
        logger.info("Creating loss function...")
        loss_fn = create_loss_function(config["training"].get("loss"))

        # Get training configuration
        training_config = config["training"]
        experiment_config = config["experiment"]

        # Create Trainer
        logger.info("-" * 60)
        logger.info("Creating trainer...")

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            device=device,
            output_dir=experiment_config["output_dir"],
            experiment_name=experiment_config["name"],
            max_epochs=max_epochs,
            eval_interval=training_config.get("eval_interval", 1),
            save_interval=training_config.get("save_interval", 10),
            early_stopping_patience=training_config.get("early_stopping_patience", 20),
            gradient_accumulation_steps=training_config.get(
                "gradient_accumulation_steps", 1
            ),
            mixed_precision=training_config.get("mixed_precision", True),
        )

        # Resume from checkpoint if specified
        if args.resume is not None:
            logger.info(f"Resuming from checkpoint: {args.resume}")
            trainer._load_checkpoint(args.resume)

        # Run training
        logger.info("-" * 60)
        logger.info("Starting training...")
        results = trainer.train()

        # Log final results
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Best IoU: {results['best_metric']:.4f}")
        logger.info(f"Best epoch: {results['best_epoch']}")
        logger.info(f"Final epoch: {results['final_epoch']}")
        logger.info(f"Early stopped: {results['early_stopped']}")
        logger.info(f"Total time: {results['total_time'] / 3600:.2f} hours")

        # Save results summary
        results_path = (
            Path(experiment_config["output_dir"])
            / experiment_config["name"]
            / "results.yaml"
        )
        results_path.parent.mkdir(parents=True, exist_ok=True)

        with open(results_path, "w", encoding="utf-8") as f:
            yaml.dump(
                {
                    "best_metric": float(results["best_metric"]),
                    "best_epoch": int(results["best_epoch"]),
                    "final_epoch": int(results["final_epoch"]),
                    "early_stopped": bool(results["early_stopped"]),
                    "total_time_seconds": float(results["total_time"]),
                    "total_time_hours": float(results["total_time"] / 3600),
                    "config_file": str(args.config),
                    "seed": args.seed,
                },
                f,
                default_flow_style=False,
            )

        logger.info(f"Results saved to: {results_path}")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.exception(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
