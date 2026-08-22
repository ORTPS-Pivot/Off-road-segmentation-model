"""
Dataset loading and data augmentation utilities.
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Callable, List, Dict, Union
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from .taxonomy import convert_mask, CANONICAL_VALUE_MAP
from .config import Config, load_config


class MaskDataset(Dataset):
    """Dataset for Off-Road Terrain Segmentation."""

    def __init__(
        self,
        data_dir: Union[str, Path],
        transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
        value_map: Optional[Dict[int, int]] = None,
        return_id: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "Color_Images"
        self.mask_dir = self.data_dir / "Segmentation"

        self.transform = transform
        self.mask_transform = mask_transform
        self.value_map = value_map or CANONICAL_VALUE_MAP
        self.return_id = return_id

        if self.image_dir.exists():
            self.data_ids = sorted([f.name for f in self.image_dir.iterdir() if not f.name.startswith(".")])
        else:
            self.data_ids = []

    def __len__(self) -> int:
        return len(self.data_ids)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, str]]:
        name = self.data_ids[idx]

        img_path = self.image_dir / name
        mask_path = self.mask_dir / name

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = convert_mask(mask, self.value_map)

        if self.transform:
            image = self.transform(image)

        if self.mask_transform:
            mask_tensor = self.mask_transform(mask)
            # ToTensor scales uint8 to [0, 1]. Multiply by 255 to restore class indices 0..10
            if isinstance(mask_tensor, torch.Tensor) and mask_tensor.dtype.is_floating_point:
                mask = mask_tensor * 255
            else:
                mask = mask_tensor

        if self.return_id:
            return image, mask, name
        return image, mask


def get_transforms(
    config_or_dict: Optional[Union[Config, Dict]] = None,
    is_train: bool = True
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Construct image and mask transforms based on spatial config.

    Args:
        config_or_dict: Config object or configuration dict.
        is_train: Whether to include training augmentations (e.g. RandomHorizontalFlip, ColorJitter).

    Returns:
        Tuple of (image_transform, mask_transform)
    """
    if config_or_dict is None:
        cfg = load_config()
    elif not isinstance(config_or_dict, Config):
        cfg = Config(config_or_dict)
    else:
        cfg = config_or_dict

    h = cfg.spatial.input_height
    w = cfg.spatial.input_width

    img_transform_list = [transforms.Resize((h, w))]

    if is_train:
        img_transform_list.extend([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ])

    img_transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image_transform = transforms.Compose(img_transform_list)

    mask_transform = transforms.Compose([
        transforms.Resize((h, w), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])

    return image_transform, mask_transform
