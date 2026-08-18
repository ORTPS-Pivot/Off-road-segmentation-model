"""
Centralized Dataset & Taxonomy Module for Offroad Terrain Perception
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import cv2

# ======================================================================
# 11-Class Taxonomy & Mapping Definitions
# ======================================================================

VALUE_MAP = {
    0: 0,        # Background
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    600: 6,      # Flowers
    700: 7,      # Logs
    800: 8,      # Rocks
    7100: 9,     # Landscape
    10000: 10    # Sky
}

value_map = VALUE_MAP  # Alias for backward compatibility

CLASS_NAMES = [
    "Background",
    "Trees",
    "Lush Bushes",
    "Dry Grass",
    "Dry Bushes",
    "Ground Clutter",
    "Flowers",
    "Logs",
    "Rocks",
    "Landscape",
    "Sky"
]

class_names = CLASS_NAMES  # Alias for backward compatibility

N_CLASSES = len(VALUE_MAP)  # 11
n_classes = N_CLASSES        # Alias for backward compatibility

COLOR_PALETTE = np.array([
    [0, 0, 0],        # Background - black
    [34, 139, 34],    # Trees - forest green
    [0, 255, 0],      # Lush Bushes - lime
    [210, 180, 140],  # Dry Grass - tan
    [139, 90, 43],    # Dry Bushes - brown
    [128, 128, 0],    # Ground Clutter - olive
    [255, 0, 255],    # Flowers - magenta
    [139, 69, 19],    # Logs - saddle brown
    [128, 128, 128],  # Rocks - gray
    [160, 82, 45],    # Landscape - sienna
    [135, 206, 235]   # Sky - sky blue
], dtype=np.uint8)

color_palette = COLOR_PALETTE  # Alias for backward compatibility


# ======================================================================
# Mask Conversion & Colorization Utilities
# ======================================================================

def convert_mask(mask):
    """
    Convert raw mask pixel values to class IDs (0..10).
    Input: PIL Image or numpy array containing raw mask values.
    Output: PIL Image containing mapped class IDs (uint8).
    """
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)

    for raw_value, new_value in VALUE_MAP.items():
        new_arr[arr == raw_value] = new_value

    return Image.fromarray(new_arr)


def mask_to_color(mask):
    """
    Convert a class mask (IDs 0..10) to an RGB color image array.
    """
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls in range(N_CLASSES):
        color_mask[mask == cls] = COLOR_PALETTE[cls]

    return color_mask


# ======================================================================
# Transformation Helpers
# ======================================================================

def get_mask_transform(size=None):
    """
    Get mask transformation pipeline using nearest-neighbor interpolation.
    """
    transform_list = []
    if size is not None:
        transform_list.append(
            transforms.Resize(size, interpolation=transforms.InterpolationMode.NEAREST)
        )
    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)


# ======================================================================
# Shared Dataset Implementation
# ======================================================================

class MaskDataset(Dataset):
    """
    Shared Dataset for Offroad Terrain Segmentation.
    Supports independent image and mask transformations.
    Ensures target mask scaling yields only integer class IDs.
    """

    def __init__(self, data_dir, transform=None, mask_transform=None, return_id=False):
        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, "Color_Images")
        self.mask_dir = os.path.join(data_dir, "Segmentation")
        self.masks_dir = self.mask_dir  # Alias for backwards compatibility

        self.transform = transform
        self.mask_transform = mask_transform
        self.return_id = return_id

        if os.path.exists(self.image_dir):
            self.data_ids = os.listdir(self.image_dir)
        else:
            self.data_ids = []

        self.ids = self.data_ids  # Alias for backwards compatibility

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]

        img_path = os.path.join(self.image_dir, data_id)
        mask_path = os.path.join(self.mask_dir, data_id)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = convert_mask(mask)

        # Apply image transform independently if provided
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        # Apply mask transform independently if provided
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
            if isinstance(mask, torch.Tensor):
                mask = (mask * 255).round()
        else:
            mask = (transforms.ToTensor()(mask) * 255).round()

        if self.return_id:
            return image, mask, data_id
        return image, mask


# ======================================================================
# Metrics Computation Utilities
# ======================================================================

def compute_iou(pred, target, num_classes=N_CLASSES, ignore_index=255):
    """
    Compute mean IoU and per-class IoUs.
    """
    if pred.dim() > 3 and pred.shape[1] == num_classes:
        pred = torch.argmax(pred, dim=1)
    pred = pred.view(-1)
    target = target.view(-1)

    ious = []

    for c in range(num_classes):
        if c == ignore_index:
            continue

        p = pred == c
        t = target == c

        intersection = (p & t).sum().float()
        union = (p | t).sum().float()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append((intersection / union).cpu().numpy().item())

    mean_iou = np.nanmean(ious)
    return mean_iou, ious


def compute_dice(pred, target, num_classes=N_CLASSES, smooth=1e-6):
    """
    Compute mean Dice coefficient and per-class Dice scores.
    """
    if pred.dim() > 3 and pred.shape[1] == num_classes:
        pred = torch.argmax(pred, dim=1)
    pred = pred.view(-1)
    target = target.view(-1)

    dices = []

    for c in range(num_classes):
        p = pred == c
        t = target == c

        intersection = (p & t).sum().float()
        dice_score = (2.0 * intersection + smooth) / (p.sum().float() + t.sum().float() + smooth)
        dices.append(dice_score.cpu().numpy().item())

    mean_dice = np.mean(dices)
    return mean_dice, dices


def compute_pixel_accuracy(pred, target):
    """
    Compute overall pixel accuracy.
    """
    if pred.dim() > 3:
        pred = torch.argmax(pred, dim=1)

    return (pred == target).float().mean().cpu().numpy().item()


# ======================================================================
# Perception Dashboard & Labeling Utilities
# ======================================================================

def draw_labels(image, mask, class_names=CLASS_NAMES, n_classes=N_CLASSES):
    """
    Draw bounding boxes and class label text overlays on segmentation mask regions.
    """
    overlay = image.copy()

    for class_id in range(1, n_classes):
        class_mask = (mask == class_id).astype(np.uint8)

        contours, _ = cv2.findContours(
            class_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area < 800:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            label = class_names[class_id] if class_id < len(class_names) else f"Class {class_id}"

            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 255, 255), 1)

            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                1
            )

            cv2.rectangle(
                overlay,
                (x, y - th - 4),
                (x + tw + 4, y),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                overlay,
                label,
                (x + 2, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    return overlay


def build_dashboard(camera, segmentation, perception):
    """
    Combine Camera, Segmentation, and Perception panels into a 3-panel dashboard.
    """
    h, w, _ = camera.shape

    dashboard = np.zeros((h, w * 3, 3), dtype=np.uint8)

    dashboard[:, 0:w] = camera
    dashboard[:, w:w * 2] = segmentation
    dashboard[:, w * 2:w * 3] = perception

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(dashboard, "Camera", (20, 40), font, 1, (255, 255, 255), 2)
    cv2.putText(dashboard, "Segmentation", (w + 20, 40), font, 1, (255, 255, 255), 2)
    cv2.putText(dashboard, "Terrain Perception", (w * 2 + 20, 40), font, 1, (255, 255, 255), 2)

    return dashboard
