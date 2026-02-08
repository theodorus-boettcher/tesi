"""
Data augmentation transforms using Albumentations.
All transforms are compatible with both images and masks.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(size=(512, 512)):
    """
    Get training transforms with data augmentation.

    Args:
        size: Tuple of (height, width) for resizing. Default is (512, 512).

    Returns:
        Albumentations Compose object with training transforms.
    """
    return A.Compose([
        A.Resize(height=size[0], width=size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            border_mode=0,
            p=0.5
        ),
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.5
        ),
        A.GaussNoise(
            var_limit=(10.0, 50.0),
            p=0.3
        ),
        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_val_transforms(size=(512, 512)):
    """
    Get validation transforms (no augmentation).

    Args:
        size: Tuple of (height, width) for resizing. Default is (512, 512).

    Returns:
        Albumentations Compose object with validation transforms.
    """
    return A.Compose([
        A.Resize(height=size[0], width=size[1]),
        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_test_transforms(size=(512, 512)):
    """
    Get test transforms (same as validation, no augmentation).

    Args:
        size: Tuple of (height, width) for resizing. Default is (512, 512).

    Returns:
        Albumentations Compose object with test transforms.
    """
    return A.Compose([
        A.Resize(height=size[0], width=size[1]),
        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])
