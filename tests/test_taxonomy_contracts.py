import pytest
import numpy as np
from PIL import Image

from offroad_segmentation.taxonomy import (
    VALUE_MAP,
    CLASS_NAMES,
    N_CLASSES,
    COLOR_PALETTE,
    convert_mask,
    mask_to_color,
)


def test_taxonomy_class_count():
    """Verify that there are exactly 11 contiguous terrain category class IDs."""
    assert N_CLASSES == 11, f"Expected 11 terrain classes, got {N_CLASSES}"
    assert len(CLASS_NAMES) == 11, f"Expected 11 class names, got {len(CLASS_NAMES)}"
    assert COLOR_PALETTE.shape == (11, 3), f"Expected color palette shape (11, 3), got {COLOR_PALETTE.shape}"


def test_value_map_raw_pixel_mappings():
    """
    Verify raw pixel values correctly map to the 11 contiguous terrain category class IDs (0..10).
    """
    expected_mappings = {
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

    assert VALUE_MAP == expected_mappings, f"VALUE_MAP drift detected. Expected {expected_mappings}, got {VALUE_MAP}"

    # Verify contiguous class IDs from 0 to 10
    mapped_class_ids = sorted(list(VALUE_MAP.values()))
    assert mapped_class_ids == list(range(11)), f"Class IDs must be contiguous 0..10, got {mapped_class_ids}"


def test_convert_mask_transformation():
    """
    Test converting raw pixel mask array / image to contiguous class ID mask.
    """
    raw_values = [0, 100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
    raw_array = np.array([raw_values], dtype=np.uint16)
    raw_image = Image.fromarray(raw_array)

    converted_img = convert_mask(raw_image)
    converted_arr = np.array(converted_img)

    expected_arr = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=np.uint8)

    np.testing.assert_array_equal(converted_arr, expected_arr)


def test_mask_to_color_transformation():
    """
    Test converting class ID mask array to RGB color map.
    """
    mask_ids = np.arange(11, dtype=np.uint8).reshape(1, 11)
    color_mask = mask_to_color(mask_ids)

    assert color_mask.shape == (1, 11, 3)
    assert color_mask.dtype == np.uint8

    for cls_id in range(11):
        np.testing.assert_array_equal(color_mask[0, cls_id], COLOR_PALETTE[cls_id])
