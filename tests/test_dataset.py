"""
Unit tests for Centralized Dataset Module & Taxonomy Baseline
"""

import os
import tempfile
import numpy as np
import torch
import pytest
from PIL import Image

import sys
sys.path.append(os.path.abspath(os.path.dirname(__file__) + "/.."))

from dataset import (
    VALUE_MAP,
    CLASS_NAMES,
    N_CLASSES,
    COLOR_PALETTE,
    convert_mask,
    mask_to_color,
    get_mask_transform,
    MaskDataset,
    compute_iou,
    compute_dice,
    compute_pixel_accuracy,
    draw_labels,
    build_dashboard
)


def test_taxonomy_11_classes():
    """Verify single 11-class taxonomy baseline across all definitions."""
    assert N_CLASSES == 11, f"Expected 11 classes, got {N_CLASSES}"
    assert len(VALUE_MAP) == 11, f"Expected 11 entries in VALUE_MAP, got {len(VALUE_MAP)}"
    assert len(CLASS_NAMES) == 11, f"Expected 11 CLASS_NAMES, got {len(CLASS_NAMES)}"
    assert len(COLOR_PALETTE) == 11, f"Expected 11 entries in COLOR_PALETTE, got {len(COLOR_PALETTE)}"

    # Check 'Flowers' (600 -> 6)
    assert VALUE_MAP[600] == 6
    assert CLASS_NAMES[6] == "Flowers"

    # Check all expected category IDs exist
    expected_raw_values = [0, 100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
    for raw in expected_raw_values:
        assert raw in VALUE_MAP


def test_target_mask_scaling_discrete_integers():
    """Verify target mask scaling output contains ONLY integer values corresponding to valid class IDs."""
    raw_mask_arr = np.array([
        [0, 100, 200],
        [300, 500, 550],
        [600, 700, 10000]
    ], dtype=np.uint16)

    raw_mask_pil = Image.fromarray(raw_mask_arr)
    mapped_mask = convert_mask(raw_mask_pil)

    # Apply nearest-neighbor resizing transform
    mask_tf = get_mask_transform((64, 64))
    mask_tensor = mask_tf(mapped_mask) * 255.0

    # Ensure mask contains only integer values
    diff = torch.abs(mask_tensor - mask_tensor.round())
    assert torch.max(diff).item() < 1e-5, "Resized mask generated non-integer / fractional values!"

    # Ensure all values are in valid class ID range [0, 10]
    unique_vals = torch.unique(mask_tensor).tolist()
    for val in unique_vals:
        assert int(val) in range(11), f"Invalid class ID generated: {val}"


def test_independent_transforms_null_image_transform():
    """Verify mask tensor conversion executes successfully when image augmentation transforms are set to None/null."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = os.path.join(tmpdir, "Color_Images")
        mask_dir = os.path.join(tmpdir, "Segmentation")
        os.makedirs(img_dir)
        os.makedirs(mask_dir)

        # Create dummy image and mask files
        dummy_img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        dummy_mask_arr = np.full((100, 100), 600, dtype=np.uint16) # Flowers
        dummy_mask = Image.fromarray(dummy_mask_arr)

        dummy_img.save(os.path.join(img_dir, "test1.png"))
        dummy_mask.save(os.path.join(mask_dir, "test1.png"))

        # Case 1: transform is None, mask_transform is provided
        ds1 = MaskDataset(tmpdir, transform=None, mask_transform=get_mask_transform((50, 50)))
        assert len(ds1) == 1
        img1, mask1 = ds1[0]
        assert isinstance(img1, torch.Tensor)
        assert isinstance(mask1, torch.Tensor)
        assert mask1.shape[-2:] == (50, 50)
        assert torch.all(mask1 == 6)

        # Case 2: both transform and mask_transform are None
        ds2 = MaskDataset(tmpdir, transform=None, mask_transform=None)
        img2, mask2 = ds2[0]
        assert isinstance(img2, torch.Tensor)
        assert isinstance(mask2, torch.Tensor)
        assert torch.all(mask2 == 6)


def test_subfolder_import_compatibility():
    """Verify subfolder scripts can import dataset definitions and receive 11 classes."""
    from Offroad_Segmentation_Scripts.train_segmentation import (
        N_CLASSES as sub_n_classes,
        value_map as sub_val_map
    )
    assert sub_n_classes == 11
    assert sub_val_map[600] == 6


def test_metrics_computation():
    """Verify IoU, Dice, and Pixel Accuracy calculations work correctly for 11 classes."""
    pred_logits = torch.zeros((2, 11, 32, 32))
    pred_logits[:, 6, :, :] = 10.0  # Predict class 6 (Flowers)
    target_mask = torch.full((2, 32, 32), 6, dtype=torch.long)

    mean_iou, class_ious = compute_iou(pred_logits, target_mask, num_classes=11)
    mean_dice, class_dices = compute_dice(pred_logits, target_mask, num_classes=11)
    pixel_acc = compute_pixel_accuracy(pred_logits, target_mask)

    assert pixel_acc == 1.0
    assert class_ious[6] == 1.0
    assert class_dices[6] == 1.0


def test_dashboard_visualization():
    """Verify perception dashboard and label drawing functions work without errors."""
    camera = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 6  # Flowers region (>800 area)

    color_seg = mask_to_color(mask)
    assert color_seg.shape == (100, 100, 3)

    perception = draw_labels(camera, mask)
    assert perception.shape == (100, 100, 3)

    dashboard = build_dashboard(camera, color_seg, perception)
    assert dashboard.shape == (100, 300, 3)
