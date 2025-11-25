import torch
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size=(256, 256)):
    """Get training augmentation pipeline."""
    return A.Compose([
        A.Resize(*image_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_transforms(image_size=(256, 256)):
    """Get validation transform pipeline."""
    return A.Compose([
        A.Resize(*image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])