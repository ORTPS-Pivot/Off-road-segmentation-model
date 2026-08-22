import os
import pytest
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

from offroad_segmentation.dataset import MaskDataset
from offroad_segmentation.taxonomy import N_CLASSES, VALUE_MAP


def test_mask_dataset_synthetic_fixture(tmp_path):
    """
    Test MaskDataset functionality using synthetic temporary directory fixtures
    without relying on external dataset files.
    """
    data_dir = tmp_path / "synthetic_dataset"
    color_dir = data_dir / "Color_Images"
    seg_dir = data_dir / "Segmentation"

    color_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)

    # Create synthetic image and mask
    img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    mask_array = np.full((100, 100), 7100, dtype=np.uint16)  # 7100 raw value maps to class 9 (Landscape)

    img_file = color_dir / "sample_001.png"
    mask_file = seg_dir / "sample_001.png"

    Image.fromarray(img_array).save(img_file)
    Image.fromarray(mask_array).save(mask_file)

    transform = transforms.Compose([
        transforms.Resize((50, 50)),
        transforms.ToTensor()
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((50, 50), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])

    dataset = MaskDataset(
        data_dir=str(data_dir),
        transform=transform,
        mask_transform=mask_transform,
        return_name=True
    )

    assert len(dataset) == 1

    image, mask, name = dataset[0]

    assert image.shape == (3, 50, 50)
    assert mask.shape == (1, 50, 50)
    assert name == "sample_001.png"

    # Mask should have value 9 everywhere (7100 -> 9)
    unique_vals = torch.unique(mask)
    assert torch.equal(unique_vals, torch.tensor([9.0]))
