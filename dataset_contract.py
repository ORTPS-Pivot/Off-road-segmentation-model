"""Shared dataset contract for the Off-Road Terrain Perception System.

Defines the canonical 11-class terrain taxonomy (including raw mask value 600
for ``Flowers``), expected split pair counts, deterministic paired-file
discovery, mask conversion helpers, and configurable dataset root resolution.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
from PIL import Image

REPO_ROOT: Path = Path(__file__).resolve().parent

DATASET_ROOT_ENV_VAR: str = "ORTPS_DATASET_ROOT"
LEGACY_DATASET_ROOT_ENV_VAR: str = "OFFROAD_DATASET_ROOT"

# Canonical 11-class mapping from raw 16-bit mask values to contiguous class IDs.
VALUE_MAP: Dict[int, int] = {
    0: 0,       # Background
    100: 1,     # Trees
    200: 2,     # Lush Bushes
    300: 3,     # Dry Grass
    500: 4,     # Dry Bushes
    550: 5,     # Ground Clutter
    600: 6,     # Flowers
    700: 7,     # Logs
    800: 8,     # Rocks
    7100: 9,    # Landscape
    10000: 10,  # Sky
}

VALID_RAW_MASK_VALUES: frozenset[int] = frozenset(VALUE_MAP.keys())

CLASS_NAMES: List[str] = [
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

RAW_VALUE_TO_CLASS_NAME: Dict[int, str] = {
    raw_val: CLASS_NAMES[class_id] for raw_val, class_id in VALUE_MAP.items()
}

N_CLASSES: int = len(VALUE_MAP)

COLOR_PALETTE: np.ndarray = np.array(
    [
        [0, 0, 0],        # 0: Background - black
        [34, 139, 34],    # 1: Trees - forest green
        [0, 255, 0],      # 2: Lush Bushes - lime
        [210, 180, 140],  # 3: Dry Grass - tan
        [139, 90, 43],    # 4: Dry Bushes - brown
        [128, 128, 0],    # 5: Ground Clutter - olive
        [255, 0, 255],    # 6: Flowers - magenta
        [139, 69, 19],    # 7: Logs - saddle brown
        [128, 128, 128],  # 8: Rocks - gray
        [160, 82, 45],    # 9: Landscape - sienna
        [135, 206, 235],  # 10: Sky - sky blue
    ],
    dtype=np.uint8,
)

# Drop-in lowercase aliases used across root and legacy scripts.
value_map = VALUE_MAP
class_names = CLASS_NAMES
n_classes = N_CLASSES
color_palette = COLOR_PALETTE

EXPECTED_SPLIT_COUNTS: Dict[str, int] = {
    "train": 2857,
    "val": 317,
    "test": 1002,
}

SPLIT_ORDER: Tuple[str, ...] = ("train", "val", "test")

CANONICAL_SPLIT_RELPATHS: Dict[str, Tuple[str, ...]] = {
    "train": ("Offroad_Segmentation_Training_Dataset", "train"),
    "val": ("Offroad_Segmentation_Training_Dataset", "val"),
    "test": ("Offroad_Segmentation_testImages",),
}

IMAGE_SUBDIR: str = "Color_Images"
MASK_SUBDIR: str = "Segmentation"

PathLike = Union[str, os.PathLike[str]]


def resolve_dataset_root(
    dataset_root: Optional[PathLike] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve dataset root directory from CLI argument, environment, or repo root.

    Precedence:
    1. Explicit ``dataset_root`` argument (e.g. ``--dataset-root``).
    2. ``ORTPS_DATASET_ROOT`` environment variable.
    3. ``OFFROAD_DATASET_ROOT`` fallback environment variable.
    4. Repository root directory.
    """
    if dataset_root is not None and str(dataset_root).strip():
        return Path(dataset_root).expanduser().resolve()

    environ = os.environ if env is None else env
    for var_name in (DATASET_ROOT_ENV_VAR, LEGACY_DATASET_ROOT_ENV_VAR):
        raw_env = environ.get(var_name, "").strip()
        if raw_env:
            return Path(raw_env).expanduser().resolve()

    return REPO_ROOT


def resolve_split_dir(
    split: str,
    dataset_root: Optional[PathLike] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve directory path for ``train``, ``val``, or ``test`` under dataset root.

    Prefers the canonical repository layout documented in ``README.md``:
    - ``<root>/Offroad_Segmentation_Training_Dataset/train``
    - ``<root>/Offroad_Segmentation_Training_Dataset/val``
    - ``<root>/Offroad_Segmentation_testImages``

    Falls back to ``<root>/<split>`` only if the canonical directory is absent
    and ``<root>/<split>`` exists on disk.
    """
    if split not in CANONICAL_SPLIT_RELPATHS:
        valid = ", ".join(SPLIT_ORDER)
        raise ValueError(f"Unknown dataset split '{split}'. Expected one of: {valid}.")

    root = resolve_dataset_root(dataset_root=dataset_root, env=env)
    canonical = root.joinpath(*CANONICAL_SPLIT_RELPATHS[split])
    if canonical.exists():
        return canonical

    flat_fallback = root / split
    if flat_fallback.exists():
        return flat_fallback

    return canonical


def resolve_dataset_paths(
    dataset_root: Optional[PathLike] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Path]:
    """Resolve dataset root and all canonical split directories."""
    root = resolve_dataset_root(dataset_root=dataset_root, env=env)
    return {
        "root": root,
        "train": resolve_split_dir("train", dataset_root=root, env=env),
        "val": resolve_split_dir("val", dataset_root=root, env=env),
        "test": resolve_split_dir("test", dataset_root=root, env=env),
    }


def validate_mask_array(
    arr: np.ndarray,
    source: Optional[str] = None,
) -> Tuple[int, ...]:
    """Validate that a decoded mask array is 2D and contains only 11-class raw values.

    Returns the sorted tuple of unique raw pixel values present in ``arr``.
    """
    location = f" in '{source}'" if source else ""
    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D single-channel segmentation mask{location}, "
            f"got shape {arr.shape}. Convert masks to single-channel class values."
        )

    unique_vals = tuple(int(v) for v in np.unique(arr).tolist())
    unmapped = [v for v in unique_vals if v not in VALID_RAW_MASK_VALUES]
    if unmapped:
        allowed = sorted(VALID_RAW_MASK_VALUES)
        raise ValueError(
            f"Unmapped raw mask pixel values {unmapped}{location}. "
            f"Allowed 11-class raw values: {allowed}."
        )
    return unique_vals


def convert_mask(
    mask: Union[Image.Image, np.ndarray],
    strict: bool = True,
) -> Image.Image:
    """Convert raw 11-class terrain mask values (0..10000) to uint8 class IDs (0..10)."""
    arr = np.asarray(mask)
    if strict:
        validate_mask_array(arr)
    elif arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D single-channel segmentation mask, got shape {arr.shape}."
        )

    new_arr = np.zeros(arr.shape, dtype=np.uint8)
    for raw_value, new_value in VALUE_MAP.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    """Convert a 2D class-ID mask (0..10) into an RGB visualization array."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id in range(N_CLASSES):
        color_mask[mask == cls_id] = COLOR_PALETTE[cls_id]
    return color_mask


def discover_paired_files(split_dir: PathLike) -> List[str]:
    """Deterministically discover sorted filenames and verify exact image/mask pairing.

    Checks that ``<split_dir>/Color_Images`` and ``<split_dir>/Segmentation`` exist,
    contains only regular files, is non-empty, and has an exact 1-to-1 match of
    filenames between ``Color_Images`` and ``Segmentation``.
    """
    split_path = Path(split_dir)
    if not split_path.is_dir():
        raise FileNotFoundError(
            f"Split directory does not exist: '{split_path}'. "
            f"Extract the dataset or pass --dataset-root / set {DATASET_ROOT_ENV_VAR}."
        )

    image_dir = split_path / IMAGE_SUBDIR
    mask_dir = split_path / MASK_SUBDIR

    missing_subdirs = [
        str(sub) for sub in (image_dir, mask_dir) if not sub.is_dir()
    ]
    if missing_subdirs:
        raise FileNotFoundError(
            f"Missing required split subdirectories in '{split_path}': {missing_subdirs}. "
            f"Each split must contain '{IMAGE_SUBDIR}/' and '{MASK_SUBDIR}/'."
        )

    image_entries = sorted(os.listdir(image_dir))
    mask_entries = sorted(os.listdir(mask_dir))

    non_file_images = [
        name for name in image_entries if not (image_dir / name).is_file()
    ]
    non_file_masks = [
        name for name in mask_entries if not (mask_dir / name).is_file()
    ]
    if non_file_images or non_file_masks:
        raise ValueError(
            f"Unexpected non-file entries inside '{split_path}': "
            f"Color_Images={non_file_images}, Segmentation={non_file_masks}. "
            f"Remove nested folders or stray directories."
        )

    image_set = set(image_entries)
    mask_set = set(mask_entries)

    missing_masks = sorted(image_set - mask_set)
    orphan_masks = sorted(mask_set - image_set)

    if missing_masks or orphan_masks:
        details = []
        if missing_masks:
            preview = missing_masks[:10]
            details.append(
                f"{len(missing_masks)} image(s) missing masks in '{MASK_SUBDIR}/' "
                f"(e.g. {preview})"
            )
        if orphan_masks:
            preview = orphan_masks[:10]
            details.append(
                f"{len(orphan_masks)} orphan mask(s) missing images in '{IMAGE_SUBDIR}/' "
                f"(e.g. {preview})"
            )
        raise ValueError(
            f"Image/mask pairing mismatch in '{split_path}': {'; '.join(details)}. "
            f"Ensure every file in '{IMAGE_SUBDIR}/' has an identically named mask in '{MASK_SUBDIR}/'."
        )

    if not image_entries:
        raise ValueError(
            f"Split directory '{split_path}' contains 0 image/mask pairs. "
            f"Populate '{IMAGE_SUBDIR}/' and '{MASK_SUBDIR}/' before running."
        )

    return image_entries
