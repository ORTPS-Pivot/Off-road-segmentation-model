"""
Visualization Engine for Terrain Perception.
Generates colorized segmentation maps, bounding box overlays, and multi-panel dashboards.
Ensures consistent color palettes and correct color channel ordering.
"""

import os
from pathlib import Path
from typing import Optional, List, Tuple, Union
import cv2
import numpy as np
from PIL import Image

from .taxonomy import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_COLOR_PALETTE,
    CANONICAL_NUM_CLASSES,
    convert_mask,
    mask_to_color as taxonomy_mask_to_color,
)
from .config import Config, load_config


def mask_to_color(mask: np.ndarray, color_palette: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Convert 2D class mask array to RGB colorized segmentation map.

    Args:
        mask: 2D numpy array of class indices (0..10).
        color_palette: (N, 3) numpy array of RGB colors. Defaults to canonical color palette.

    Returns:
        (H, W, 3) uint8 numpy array in RGB channel order.
    """
    return taxonomy_mask_to_color(mask, color_palette=color_palette)


def draw_labels(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    class_names: Optional[List[str]] = None,
    min_area: int = 800
) -> np.ndarray:
    """
    Draw bounding boxes and terrain class text labels for detected regions on overlay image.

    Args:
        image_rgb: (H, W, 3) uint8 image array in RGB format.
        mask: (H, W) uint8 class mask array.
        class_names: List of class names. Defaults to CANONICAL_CLASS_NAMES.
        min_area: Minimum area in pixels to draw bounding box and label.

    Returns:
        (H, W, 3) uint8 overlay image in RGB format.
    """
    if class_names is None:
        class_names = CANONICAL_CLASS_NAMES

    num_classes = min(len(class_names), CANONICAL_NUM_CLASSES)
    overlay = image_rgb.copy()

    for class_id in range(1, num_classes):
        class_mask = (mask == class_id).astype(np.uint8)

        contours, _ = cv2.findContours(
            class_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            label = class_names[class_id]

            # Draw bounding box (White border)
            cv2.rectangle(
                overlay,
                (x, y),
                (x + w, y + h),
                (255, 255, 255),
                1
            )

            # Get text size
            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                1
            )

            # Draw background box for text
            cv2.rectangle(
                overlay,
                (x, y - th - 4),
                (x + tw + 4, y),
                (0, 0, 0),
                -1
            )

            # Draw text label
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


def build_dashboard(
    camera_rgb: np.ndarray,
    segmentation_rgb: np.ndarray,
    perception_rgb: np.ndarray
) -> np.ndarray:
    """
    Construct standardized 3-panel terrain perception dashboard frame.
    Panels: Camera Feed | Segmentation Map | Terrain Perception Dashboard.

    Args:
        camera_rgb: (H, W, 3) camera image in RGB format.
        segmentation_rgb: (H, W, 3) colorized segmentation map in RGB format.
        perception_rgb: (H, W, 3) perception overlay in RGB format.

    Returns:
        (H, W*3, 3) dashboard frame in RGB format.
    """
    h, w, _ = camera_rgb.shape

    dashboard = np.zeros((h, w * 3, 3), dtype=np.uint8)

    dashboard[:, 0:w] = camera_rgb
    dashboard[:, w:w * 2] = segmentation_rgb
    dashboard[:, w * 2:w * 3] = perception_rgb

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Draw header text labels (White text)
    cv2.putText(dashboard, "Camera", (20, 40), font, 1, (255, 255, 255), 2)
    cv2.putText(dashboard, "Segmentation", (w + 20, 40), font, 1, (255, 255, 255), 2)
    cv2.putText(dashboard, "Terrain Perception", (w * 2 + 20, 40), font, 1, (255, 255, 255), 2)

    return dashboard


def save_image_rgb(output_path: Union[str, Path], image_rgb: np.ndarray) -> None:
    """
    Save an RGB image array to disk, properly converting to BGR for cv2.imwrite.

    Args:
        output_path: Path to save file.
        image_rgb: (H, W, 3) uint8 numpy array in RGB format.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), image_bgr)


def colorize_directory(
    input_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[Union[Config, dict]] = None
) -> None:
    """
    Batch colorize segmentation mask images in a directory using canonical taxonomy.

    Args:
        input_dir: Directory containing input mask image files.
        output_dir: Directory to save colorized images. Defaults to <input_dir>/colorized.
        config: Config object or dict (optional).
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"[Visualization] Input directory '{input_dir}' does not exist.")
        return

    if output_dir is None:
        out_path = input_path / "colorized"
    else:
        out_path = Path(output_dir)

    out_path.mkdir(parents=True, exist_ok=True)

    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
    image_files = [f for f in input_path.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]

    print(f"[Visualization] Found {len(image_files)} image files in '{input_dir}' to colorize.")

    for img_file in sorted(image_files):
        # Read raw mask
        mask_pil = Image.open(img_file)
        # Convert mask raw values (e.g., 0, 100, 200...) to canonical class IDs (0..10)
        converted_mask_pil = convert_mask(mask_pil)
        mask_arr = np.array(converted_mask_pil)

        color_mask_rgb = mask_to_color(mask_arr)

        save_path = out_path / f"{img_file.stem}.png"
        save_image_rgb(save_path, color_mask_rgb)

    print(f"[Visualization] Colorized output saved to '{out_path}'.")
