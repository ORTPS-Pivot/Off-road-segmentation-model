import numpy as np

# Mapping from raw mask pixel values to contiguous class IDs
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
    [0, 0, 0],       # 0: Background - black
    [34, 139, 34],   # 1: Trees - forest green
    [0, 255, 0],     # 2: Lush Bushes - lime green
    [210, 180, 140], # 3: Dry Grass - tan
    [139, 90, 43],   # 4: Dry Bushes - brown
    [128, 128, 0],   # 5: Ground Clutter - olive
    [255, 0, 255],   # 6: Flowers - magenta
    [139, 69, 19],   # 7: Logs - saddle brown
    [128, 128, 128], # 8: Rocks - gray
    [160, 82, 45],   # 9: Landscape - sienna
    [135, 206, 235]  # 10: Sky - sky blue
], dtype=np.uint8)

# Aliases for backwards compatibility with legacy scripts
value_map = VALUE_MAP
class_names = CLASS_NAMES
n_classes = N_CLASSES
color_palette = COLOR_PALETTE
