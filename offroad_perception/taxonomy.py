"""
Canonical 11-Class Taxonomy Definitions and Mask Conversion Utilities.
Enforces a single source of truth for class mappings across all modules.
"""

import numpy as np
from PIL import Image
from typing import Dict, List, Union, Optional

CANONICAL_CLASS_NAMES: List[str] = [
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
    "Sky",
]

CANONICAL_NUM_CLASSES: int = len(CANONICAL_CLASS_NAMES)  # 11

CANONICAL_VALUE_MAP: Dict[int, int] = {
    0: 0,
    100: 1,
    200: 2,
    300: 3,
    500: 4,
    550: 5,
    600: 6,
    700: 7,
    800: 8,
    7100: 9,
    10000: 10,
}

CANONICAL_COLOR_PALETTE: np.ndarray = np.array([
    [0, 0, 0],          # Background - Black
    [34, 139, 34],      # Trees - Forest Green
    [0, 255, 0],        # Lush Bushes - Lime
    [210, 180, 140],    # Dry Grass - Tan
    [139, 90, 43],      # Dry Bushes - Brown
    [128, 128, 0],      # Ground Clutter - Olive
    [255, 0, 255],      # Flowers - Magenta
    [139, 69, 19],      # Logs - Saddle Brown
    [128, 128, 128],    # Rocks - Gray
    [160, 82, 45],      # Landscape - Sienna
    [135, 206, 235],    # Sky - Sky Blue
], dtype=np.uint8)

CANONICAL_CLASS_WEIGHTS: List[float] = [
    0.5, 2.0, 1.8, 1.0, 2.5, 1.8, 2.0, 6.0, 3.0, 0.6, 0.4
]


def convert_mask(mask: Union[Image.Image, np.ndarray], value_map: Optional[Dict[int, int]] = None) -> Image.Image:
    """
    Convert raw mask values to canonical class indices (0..10).

    Args:
        mask: PIL Image or numpy array containing raw mask values.
        value_map: Dictionary mapping raw values to class indices. Defaults to CANONICAL_VALUE_MAP.

    Returns:
        PIL Image with pixel values converted to class indices (uint8).
    """
    if value_map is None:
        value_map = CANONICAL_VALUE_MAP

    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)

    for raw_value, class_idx in value_map.items():
        new_arr[arr == raw_value] = class_idx

    return Image.fromarray(new_arr)


def mask_to_color(mask: np.ndarray, color_palette: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Convert a 2D class mask array to an RGB color mask.

    Args:
        mask: 2D numpy array of class indices (0..10).
        color_palette: (N, 3) numpy array of RGB colors. Defaults to CANONICAL_COLOR_PALETTE.

    Returns:
        (H, W, 3) uint8 numpy array in RGB format.
    """
    if color_palette is None:
        color_palette = CANONICAL_COLOR_PALETTE

    h, w = mask.shape
    num_classes = len(color_palette)
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls in range(num_classes):
        color_mask[mask == cls] = color_palette[cls]

    return color_mask
