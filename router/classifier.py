"""MobileNetV3-Small based category classifier for MVTec AD."""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]


class MVTecRouter(nn.Module):
    """MobileNetV3-Small fine-tuned for MVTec AD category classification."""

    def __init__(self, num_classes: int = 15, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        # Replace classifier head: 1024 -> num_classes
        self.backbone.classifier[-1] = nn.Linear(1024, num_classes)

        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @torch.no_grad()
    def predict(self, image: Image.Image) -> tuple[int, float, str]:
        """Predict category for a single PIL image.

        Returns:
            (category_index, confidence, category_name)
        """
        self.eval()
        device = next(self.parameters()).device
        x = self.preprocess(image).unsqueeze(0).to(device)
        logits = self(x)
        probs = torch.softmax(logits, dim=1)
        conf, idx = probs.max(dim=1)
        idx = idx.item()
        return idx, conf.item(), MVTEC_CATEGORIES[idx]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
