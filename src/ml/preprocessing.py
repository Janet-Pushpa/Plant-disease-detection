"""Shared image loading and preprocessing for training and inference."""

from pathlib import Path
from typing import BinaryIO, Tuple, Union

from PIL import Image, ImageOps
import torch
from torchvision import transforms

IMAGE_SIZE: Tuple[int, int] = (224, 224)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

ImageSource = Union[str, Path, BinaryIO, Image.Image]


def load_image_rgb(source: ImageSource) -> Image.Image:
    """Load an image, apply EXIF orientation correction, and convert to RGB."""
    if isinstance(source, Image.Image):
        corrected = ImageOps.exif_transpose(source)
        return corrected.convert("RGB")

    with Image.open(source) as img:
        img.load()
        corrected = ImageOps.exif_transpose(img)
        return corrected.convert("RGB")


def get_eval_transform(image_size: Tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    """Return deterministic evaluation/inference transforms."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_train_transform(image_size: Tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    """Return training transforms with field-robust augmentations."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_image(
    source: ImageSource,
    transform: transforms.Compose | None = None,
    add_batch_dim: bool = False,
) -> torch.Tensor:
    """Load and transform an image into a normalized RGB tensor."""
    image = load_image_rgb(source)
    active_transform = transform if transform is not None else get_eval_transform()
    tensor = active_transform(image)
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    return tensor
