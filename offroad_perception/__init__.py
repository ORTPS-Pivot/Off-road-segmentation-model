"""
Off-Road Terrain Perception Core Package.

Provides a centralized single source of truth for model configurations,
canonical 11-class taxonomy, dataset loading, model creation, metrics, and visualization.
"""

__version__ = "1.0.0"

from .config import load_config, Config
from .taxonomy import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_NUM_CLASSES,
    CANONICAL_VALUE_MAP,
    CANONICAL_COLOR_PALETTE,
    CANONICAL_CLASS_WEIGHTS,
    convert_mask,
    mask_to_color,
)
from .dataset import MaskDataset, get_transforms
from .metrics import compute_iou, compute_pixel_accuracy, compute_dice, evaluate_metrics
from .visualization import draw_labels, build_dashboard, colorize_directory
from .trainer import Trainer, train_model
from .evaluator import Evaluator, evaluate_model

__all__ = [
    "load_config",
    "Config",
    "CANONICAL_CLASS_NAMES",
    "CANONICAL_NUM_CLASSES",
    "CANONICAL_VALUE_MAP",
    "CANONICAL_COLOR_PALETTE",
    "CANONICAL_CLASS_WEIGHTS",
    "convert_mask",
    "mask_to_color",
    "MaskDataset",
    "get_transforms",
    "compute_iou",
    "compute_pixel_accuracy",
    "compute_dice",
    "evaluate_metrics",
    "draw_labels",
    "build_dashboard",
    "colorize_directory",
    "Trainer",
    "train_model",
    "Evaluator",
    "evaluate_model",
]
