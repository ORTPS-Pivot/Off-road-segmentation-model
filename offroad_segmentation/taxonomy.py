import numpy as np
from PIL import Image

VALUE_MAP = {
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
    10000: 10
}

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

N_CLASSES = len(VALUE_MAP)

COLOR_PALETTE = np.array([
    [0, 0, 0],
    [34, 139, 34],
    [0, 255, 0],
    [210, 180, 140],
    [139, 90, 43],
    [128, 128, 0],
    [255, 0, 255],
    [139, 69, 19],
    [128, 128, 128],
    [160, 82, 45],
    [135, 206, 235]
], dtype=np.uint8)


def convert_mask(mask):
    """
    Convert raw segmentation mask pixel values to contiguous class IDs (0 to N_CLASSES-1).
    """
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)

    for raw_val, new_val in VALUE_MAP.items():
        new_arr[arr == raw_val] = new_val

    return Image.fromarray(new_arr)


def mask_to_color(mask):
    """
    Convert class ID mask (H, W) to RGB color mask (H, W, 3).
    """
    mask_np = np.array(mask)
    h, w = mask_np.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls in range(N_CLASSES):
        color_mask[mask_np == cls] = COLOR_PALETTE[cls]

    return color_mask
