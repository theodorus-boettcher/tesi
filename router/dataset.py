"""Classification dataset for MVTec AD category routing."""

from pathlib import Path
from typing import Literal

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from torch.utils.data import Dataset

from .classifier import MVTEC_CATEGORIES


def get_transforms(split: Literal["train", "val"], image_size: int = 224):
    if split == "train":
        return A.Compose([
            A.Resize(256, 256),
            A.RandomCrop(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


class MVTecClassificationDataset(Dataset):
    """Dataset that loads 'train/good' images from all MVTec AD categories."""

    def __init__(
        self,
        root: str | Path,
        split: Literal["train", "val"] = "train",
        image_size: int = 224,
        val_ratio: float = 0.2,
        seed: int = 42,
    ):
        self.root = Path(root)
        self.transform = get_transforms(split, image_size)
        self.samples: list[tuple[Path, int]] = []

        rng = np.random.RandomState(seed)

        for label, category in enumerate(MVTEC_CATEGORIES):
            good_dir = self.root / category / "train" / "good"
            if not good_dir.exists():
                raise FileNotFoundError(f"Missing directory: {good_dir}")
            paths = sorted(good_dir.glob("*.png"))
            rng.shuffle(paths)
            n_val = max(1, int(len(paths) * val_ratio))
            if split == "val":
                selected = paths[:n_val]
            else:
                selected = paths[n_val:]
            self.samples.extend((p, label) for p in selected)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = cv2.imread(str(path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transformed = self.transform(image=image)
        return transformed["image"], label
