"""Full inference pipeline: image in -> classification + segmentation out."""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from router.classifier import MVTecRouter, MVTEC_CATEGORIES
from pipeline.model_manager import ModelManager, ModelNotFoundError

logger = logging.getLogger(__name__)


class LowConfidenceError(Exception):
    """Raised when router confidence is below threshold."""


@dataclass
class InspectionResult:
    """Result of the inspection pipeline."""
    category: str
    confidence: float
    defect_mask: np.ndarray   # Binary mask [H, W], uint8, 0=ok 1=defect
    defect_area_pct: float
    has_defect: bool


class Inspector:
    """Orchestrates the full defect inspection pipeline.

    Pipeline steps:
        1. Classify image category (router) — skipped if category provided
        2. Check router confidence against threshold
        3. Load segmentation model for the category (cached)
        4. Preprocess image, run segmentation inference
        5. Return InspectionResult with mask and stats
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Dict with keys:
                - router_checkpoint: path to router .pth file
                - config_dir: directory with model configs (default: "configs")
                - device: "auto", "cuda", or "cpu" (default: "auto")
                - max_models: LRU cache size (default: 3)
                - confidence_threshold: min router confidence (default: 0.8)
        """
        device_str = config.get("device", "auto")
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        self.confidence_threshold = config.get("confidence_threshold", 0.8)

        # Initialize router
        self.router = MVTecRouter(num_classes=len(MVTEC_CATEGORIES), pretrained=False)
        router_ckpt = config.get("router_checkpoint", "experiments/router/checkpoints/router_best.pth")
        checkpoint = torch.load(router_ckpt, map_location=self.device, weights_only=False)
        self.router.load_state_dict(checkpoint["model_state_dict"])
        self.router = self.router.to(self.device)
        self.router.eval()
        logger.info("Router loaded from %s", router_ckpt)

        # Initialize model manager
        self.model_manager = ModelManager(
            config_dir=config.get("config_dir", "configs"),
            device=device_str,
            max_models=config.get("max_models", 3),
        )

        # Segmentation preprocessing (ImageNet normalization)
        self._normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    @torch.no_grad()
    def inspect(
        self,
        image: Image.Image,
        category: str | None = None,
    ) -> InspectionResult:
        """Run the full inspection pipeline on a single image.

        Args:
            image: PIL RGB image to inspect.
            category: If provided, skip router and use this category directly.

        Returns:
            InspectionResult with category, confidence, defect mask, and stats.

        Raises:
            LowConfidenceError: If router confidence < threshold (when category not provided).
            ModelNotFoundError: If no segmentation model exists for the category.
        """
        original_size = image.size  # (W, H)

        # Step 1: Classify
        if category is not None:
            confidence = 1.0
        else:
            _, confidence, category = self.router.predict(image)
            logger.info("Router: %s (%.2f%%)", category, confidence * 100)

            # Step 2: Confidence check
            if confidence < self.confidence_threshold:
                raise LowConfidenceError(
                    f"Router confidence {confidence:.2f} is below threshold "
                    f"{self.confidence_threshold:.2f} for category '{category}'"
                )

        # Step 3: Load segmentation model
        model = self.model_manager.get_model(category)

        # Get target size from model's config
        model_config = self.model_manager.get_model_config(category)
        target_size = model_config.get("data", {}).get("target_size", [512, 512])
        if isinstance(target_size, list):
            target_size = tuple(target_size)

        # Step 4: Preprocess
        pixel_values = self._preprocess(image, target_size)
        pixel_values = pixel_values.to(self.device)

        # Step 5: Infer
        outputs = model(pixel_values)
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        else:
            logits = outputs

        # Get predictions at original image size (H, W)
        original_hw = (original_size[1], original_size[0])
        predictions = model.get_predictions(logits, original_hw)
        defect_mask = predictions.squeeze(0).cpu().numpy().astype(np.uint8)

        # Step 6: Compute stats and return
        total_pixels = defect_mask.size
        defect_pixels = int(defect_mask.sum())
        defect_area_pct = (defect_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        return InspectionResult(
            category=category,
            confidence=confidence,
            defect_mask=defect_mask,
            defect_area_pct=defect_area_pct,
            has_defect=defect_pixels > 0,
        )

    def _preprocess(self, image: Image.Image, target_size: tuple[int, int]) -> torch.Tensor:
        """Resize, convert to tensor, normalize with ImageNet stats.

        Args:
            image: PIL RGB image.
            target_size: (H, W) to resize to.

        Returns:
            Tensor of shape [1, 3, H, W].
        """
        image = image.convert("RGB")
        image = image.resize((target_size[1], target_size[0]), Image.BILINEAR)
        tensor = transforms.functional.to_tensor(image)  # [3, H, W], float32 [0, 1]
        tensor = self._normalize(tensor)
        return tensor.unsqueeze(0)  # [1, 3, H, W]
