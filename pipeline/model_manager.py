"""Model manager with lazy loading and LRU caching for segmentation models."""

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import torch
import yaml

from models.base import BaseSegmentationModel
from models.segformer.model import SegFormerWrapper
from models.hrnet_ocr.model import HRNetOCRWrapper

logger = logging.getLogger(__name__)


class ModelNotFoundError(Exception):
    """Raised when no checkpoint exists for a requested category."""


class ModelManager:
    """Manages segmentation model loading with LRU caching.

    Discovers available models by scanning config files, builds the correct
    model class, loads checkpoint weights, and maintains an LRU cache to
    limit GPU memory usage.
    """

    def __init__(
        self,
        config_dir: str = "configs",
        device: str = "auto",
        max_models: int = 3,
    ):
        self.config_dir = Path(config_dir)
        self.max_models = max_models

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # LRU cache: OrderedDict[category, (model, config)]
        self._cache: OrderedDict[str, tuple[BaseSegmentationModel, dict]] = OrderedDict()

        # Discover all available model configs
        self._registry = self._discover_models()

    def _discover_models(self) -> dict[str, dict]:
        """Scan config_dir for category model configs.

        Returns dict mapping category -> {model_type, config_path, config, checkpoint_path}.
        If both segformer and hrnet_ocr configs exist for a category, segformer wins.
        """
        registry: dict[str, dict] = {}

        if not self.config_dir.exists():
            logger.warning("Config directory %s does not exist", self.config_dir)
            return registry

        # Search for segformer configs first (preferred), then hrnet_ocr
        for pattern, model_type in [("*_segformer.yaml", "segformer"), ("*_hrnet_ocr.yaml", "hrnet_ocr")]:
            for config_path in sorted(self.config_dir.glob(pattern)):
                # Extract category name: e.g. "bottle_segformer.yaml" -> "bottle"
                stem = config_path.stem  # "bottle_segformer"
                suffix = f"_{model_type}"
                if not stem.endswith(suffix):
                    continue
                category = stem[: -len(suffix)]

                # Skip if already registered (segformer takes priority)
                if category in registry:
                    continue

                try:
                    with open(config_path, "r", encoding="utf-8") as f:
                        config = yaml.safe_load(f)
                except Exception:
                    logger.warning("Failed to parse config %s", config_path)
                    continue

                experiment = config.get("experiment", {})
                exp_name = experiment.get("name", f"{model_type}_{category}")
                output_dir = experiment.get("output_dir", "experiments")
                checkpoint_path = Path(output_dir) / exp_name / "checkpoints" / "best_model.pth"

                registry[category] = {
                    "model_type": model_type,
                    "config_path": str(config_path),
                    "config": config,
                    "checkpoint_path": str(checkpoint_path),
                }

        logger.info("Discovered models for %d categories: %s", len(registry), list(registry.keys()))
        return registry

    def get_model(self, category: str) -> BaseSegmentationModel:
        """Load or retrieve from cache the segmentation model for a category.

        Raises:
            ModelNotFoundError: If no config/checkpoint exists for this category.
        """
        # Check cache first
        if category in self._cache:
            # Move to end (most recently used)
            self._cache.move_to_end(category)
            model, _ = self._cache[category]
            return model

        # Check registry
        if category not in self._registry:
            raise ModelNotFoundError(
                f"No model config found for category '{category}'. "
                f"Available: {list(self._registry.keys())}"
            )

        entry = self._registry[category]
        checkpoint_path = Path(entry["checkpoint_path"])

        if not checkpoint_path.exists():
            raise ModelNotFoundError(
                f"Checkpoint not found for '{category}' at {checkpoint_path}. "
                f"Train the model first."
            )

        # Evict LRU if cache is full
        while len(self._cache) >= self.max_models:
            evicted_cat, (evicted_model, _) = self._cache.popitem(last=False)
            evicted_model.cpu()
            del evicted_model
            logger.info("Evicted model for '%s' from cache", evicted_cat)

        # Build and load model
        model = self._build_model(entry["config"]["model"])
        checkpoint = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)
        model.eval()

        self._cache[category] = (model, entry["config"])
        logger.info("Loaded model for '%s' (%s) on %s", category, entry["model_type"], self.device)

        return model

    def _build_model(self, model_config: dict) -> BaseSegmentationModel:
        """Build a segmentation model from config (same logic as evaluate.py)."""
        model_type = model_config.get("type", "segformer").lower()
        variant = model_config.get("variant", "b2" if model_type == "segformer" else "w48")
        num_classes = model_config.get("num_classes", 2)

        if model_type == "segformer":
            return SegFormerWrapper(
                variant=variant,
                num_classes=num_classes,
                pretrained=False,
            )
        elif model_type in ("hrnet_ocr", "hrnet-ocr"):
            return HRNetOCRWrapper(
                variant=variant,
                num_classes=num_classes,
                pretrained=False,
                ocr_mid_channels=model_config.get("ocr_mid_channels", 512),
                ocr_key_channels=model_config.get("ocr_key_channels", 256),
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def list_available(self) -> dict[str, dict]:
        """Return info about all discovered models.

        Returns:
            {category: {model_type, checkpoint_path, loaded, checkpoint_exists}}
        """
        result = {}
        for category, entry in self._registry.items():
            result[category] = {
                "model_type": entry["model_type"],
                "checkpoint_path": entry["checkpoint_path"],
                "checkpoint_exists": Path(entry["checkpoint_path"]).exists(),
                "loaded": category in self._cache,
            }
        return result

    def unload_all(self) -> None:
        """Clear cache and free GPU memory."""
        for category, (model, _) in self._cache.items():
            model.cpu()
            del model
            logger.info("Unloaded model for '%s'", category)
        self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_model_config(self, category: str) -> Optional[dict]:
        """Get the full config dict for a category, or None if not found."""
        entry = self._registry.get(category)
        return entry["config"] if entry else None
