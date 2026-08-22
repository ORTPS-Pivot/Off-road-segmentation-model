import numpy as np
from PIL import Image
from offroad_perception.taxonomy import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_NUM_CLASSES,
    CANONICAL_VALUE_MAP,
    CANONICAL_COLOR_PALETTE,
    convert_mask,
    mask_to_color,
)


def test_taxonomy_constants():
    assert CANONICAL_NUM_CLASSES == 11
    assert len(CANONICAL_CLASS_NAMES) == 11
    assert len(CANONICAL_VALUE_MAP) == 11
    assert CANONICAL_COLOR_PALETTE.shape == (11, 3)
    assert "Flowers" in CANONICAL_CLASS_NAMES


def test_convert_mask():
    # Create synthetic raw mask with raw values (e.g. 0, 100, 200, 600, 10000)
    raw_arr = np.array([
        [0, 100, 200],
        [300, 500, 550],
        [600, 700, 800],
        [7100, 10000, 0]
    ], dtype=np.uint16)

    raw_pil = Image.fromarray(raw_arr)
    converted_pil = convert_mask(raw_pil)
    converted_arr = np.array(converted_pil)

    expected_arr = np.array([
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 0]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(converted_arr, expected_arr)


def test_mask_to_color():
    mask = np.array([
        [0, 1, 6],
        [10, 8, 2]
    ], dtype=np.uint8)

    color_mask = mask_to_color(mask)
    assert color_mask.shape == (2, 3, 3)
    assert color_mask.dtype == np.uint8

    # Background (0) -> [0, 0, 0]
    np.testing.assert_array_equal(color_mask[0, 0], [0, 0, 0])
    # Trees (1) -> [34, 139, 34]
    np.testing.assert_array_equal(color_mask[0, 1], [34, 139, 34])
    # Flowers (6) -> [255, 0, 255]
    np.testing.assert_array_equal(color_mask[0, 2], [255, 0, 255])
    # Sky (10) -> [135, 206, 235]
    np.testing.assert_array_equal(color_mask[1, 0], [135, 206, 235])
