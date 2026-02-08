"""
Simple logging utility for training experiments.

Provides console output, text file logging, and CSV metrics tracking
without external dependencies like W&B or TensorBoard.
"""

import csv
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class Logger:
    """
    Logger class for training experiments.

    Features:
        - Console output via Python logging
        - Text file logging with timestamps
        - CSV metrics file for structured data

    Example:
        logger = Logger("logs/experiment.log")
        logger.log_config({"lr": 0.001, "batch_size": 32})
        logger.log_metrics(epoch=1, train_metrics={"loss": 0.5}, val_metrics={"loss": 0.4, "iou": 0.8})
    """

    def __init__(self, log_file: str) -> None:
        """
        Initialize logger with console and file handlers.

        Args:
            log_file: Path to the log file (e.g., "logs/experiment.log")
        """
        self.log_file = Path(log_file)
        self.log_dir = self.log_file.parent

        # Create log directory if it doesn't exist
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Setup logger
        self.logger = logging.getLogger(f"training_{id(self)}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []  # Clear any existing handlers

        # Create formatter with timestamp
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # File handler
        file_handler = logging.FileHandler(self.log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        # Setup CSV metrics file
        self.metrics_csv_path = self.log_dir / "metrics.csv"
        self._init_metrics_csv()

        # Log initialization
        self.info(f"Logger initialized. Log file: {self.log_file}")
        self.info(f"Metrics CSV: {self.metrics_csv_path}")

    def _init_metrics_csv(self) -> None:
        """
        Create CSV file with header for metrics tracking.

        CSV columns:
            epoch, train_loss, val_loss, val_iou, val_dice, val_precision, val_recall, val_f1
        """
        header = [
            "epoch",
            "train_loss",
            "val_loss",
            "val_iou",
            "val_dice",
            "val_precision",
            "val_recall",
            "val_f1"
        ]

        # Only write header if file doesn't exist
        if not self.metrics_csv_path.exists():
            with open(self.metrics_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(header)

    def log_metrics(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float]
    ) -> None:
        """
        Log metrics to console, file, and CSV.

        Args:
            epoch: Current epoch number
            train_metrics: Dictionary with training metrics (expects 'loss' key)
            val_metrics: Dictionary with validation metrics
                        (expects 'loss', 'iou', 'dice', 'precision', 'recall', 'f1' keys)
        """
        # Extract metrics with defaults
        train_loss = train_metrics.get('loss', 0.0)
        val_loss = val_metrics.get('loss', 0.0)
        val_iou = val_metrics.get('iou', 0.0)
        val_dice = val_metrics.get('dice', 0.0)
        val_precision = val_metrics.get('precision', 0.0)
        val_recall = val_metrics.get('recall', 0.0)
        val_f1 = val_metrics.get('f1', 0.0)

        # Format message for console and file
        msg = (
            f"Epoch {epoch:4d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"IoU: {val_iou:.4f} | "
            f"Dice: {val_dice:.4f} | "
            f"Precision: {val_precision:.4f} | "
            f"Recall: {val_recall:.4f} | "
            f"F1: {val_f1:.4f}"
        )
        self.info(msg)

        # Write to CSV
        row = [
            epoch,
            f"{train_loss:.6f}",
            f"{val_loss:.6f}",
            f"{val_iou:.6f}",
            f"{val_dice:.6f}",
            f"{val_precision:.6f}",
            f"{val_recall:.6f}",
            f"{val_f1:.6f}"
        ]

        with open(self.metrics_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def info(self, msg: str) -> None:
        """
        Log info level message.

        Args:
            msg: Message to log
        """
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        """
        Log warning level message.

        Args:
            msg: Message to log
        """
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        """
        Log error level message.

        Args:
            msg: Message to log
        """
        self.logger.error(msg)

    def log_config(self, config_dict: Dict[str, Any]) -> None:
        """
        Log configuration dictionary at the start of training.

        Args:
            config_dict: Dictionary containing configuration parameters
        """
        self.info("=" * 60)
        self.info("CONFIGURATION")
        self.info("=" * 60)

        for key, value in config_dict.items():
            self.info(f"  {key}: {value}")

        self.info("=" * 60)

        # Also save config to a separate file for reference
        config_file = self.log_dir / "config.txt"
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(f"Configuration logged at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n")
            for key, value in config_dict.items():
                f.write(f"{key}: {value}\n")
