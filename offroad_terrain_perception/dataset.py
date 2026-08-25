import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from offroad_terrain_perception.constants import VALUE_MAP, COLOR_PALETTE, N_CLASSES

def convert_mask(mask, value_mapping=None):
    """
    Convert raw mask pixel values to contiguous class indices (0 to N-1).
    
    Args:
        mask (Image or np.ndarray): Raw input mask.
        value_mapping (dict, optional): Map from raw pixel values to class IDs.
        
    Returns:
        PIL.Image: Image with converted class ID pixel values.
    """
    if value_mapping is None:
        value_mapping = VALUE_MAP
        
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)

    for raw_value, new_value in value_mapping.items():
        new_arr[arr == raw_value] = new_value

    return Image.fromarray(new_arr)


def mask_to_color(mask, palette=None, num_classes=None):
    """
    Convert a class ID mask into a color-coded RGB image.
    
    Args:
        mask (np.ndarray): HxW array with class IDs.
        palette (np.ndarray, optional): Nx3 uint8 RGB palette array.
        num_classes (int, optional): Number of total classes.
        
    Returns:
        np.ndarray: HxWx3 uint8 RGB image array.
    """
    if palette is None:
        palette = COLOR_PALETTE
    if num_classes is None:
        num_classes = N_CLASSES

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls in range(num_classes):
        if cls < len(palette):
            color_mask[mask == cls] = palette[cls]

    return color_mask


class MaskDataset(Dataset):
    """
    Dataset loader for off-road terrain segmentation images and masks.
    """
    def __init__(self, data_dir, transform=None, mask_transform=None, value_mapping=None):
        self.image_dir = os.path.join(data_dir, "Color_Images")
        self.mask_dir = os.path.join(data_dir, "Segmentation")

        self.transform = transform
        self.mask_transform = mask_transform
        self.value_mapping = value_mapping if value_mapping is not None else VALUE_MAP

        if os.path.exists(self.image_dir):
            self.data_ids = os.listdir(self.image_dir)
        else:
            self.data_ids = []
            
        self.ids = self.data_ids

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        name = self.data_ids[idx]

        img_path = os.path.join(self.image_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = convert_mask(mask, self.value_mapping)

        if self.transform:
            image = self.transform(image)

        if self.mask_transform:
            mask = self.mask_transform(mask) * 255

        return image, mask, name
