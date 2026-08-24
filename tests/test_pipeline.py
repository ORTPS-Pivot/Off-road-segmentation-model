import os
import sys
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_segmentation import MaskDataset as RootTrainMaskDataset, Evaluator, convert_mask, n_classes, class_names


def test_integer_target_and_no_float_scaling(tmp_path):
    """
    Requirement 1: Dataset loaders must transform raw mask images directly into integer target tensors
    without floating-point division or multiplication.
    Acceptance Criteria 1: All dataset loaders convert raw masks directly to long-integer tensors without
    floating-point scaling operations.
    """
    color_dir = tmp_path / "Color_Images"
    seg_dir = tmp_path / "Segmentation"
    color_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)

    # Create dummy color image
    dummy_img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    dummy_img.save(color_dir / "sample1.png")

    # Create dummy raw mask with raw values 0, 100, 200, 7100, 10000
    raw_mask_arr = np.zeros((100, 100), dtype=np.uint16)
    raw_mask_arr[0:20, :] = 0
    raw_mask_arr[20:40, :] = 100
    raw_mask_arr[40:60, :] = 200
    raw_mask_arr[60:80, :] = 7100
    raw_mask_arr[80:100, :] = 10000

    raw_mask_img = Image.fromarray(raw_mask_arr)
    raw_mask_img.save(seg_dir / "sample1.png")

    mask_transform = transforms.Compose([
        transforms.Resize((50, 50), interpolation=transforms.InterpolationMode.NEAREST)
    ])

    dataset = RootTrainMaskDataset(str(tmp_path), transform=None, mask_transform=mask_transform)
    img, mask = dataset[0]

    # Verify target tensor dtype is long integer (torch.int64)
    assert mask.dtype == torch.int64, f"Expected torch.int64 target tensor, got {mask.dtype}"

    # Verify target tensor values are exact converted integer class IDs (0, 1, 2, 9, 10)
    unique_vals = torch.unique(mask).tolist()
    expected_vals = [0, 1, 2, 9, 10]
    assert sorted(unique_vals) == sorted(expected_vals), f"Expected class IDs {expected_vals}, got {unique_vals}"


def test_nearest_neighbor_interpolation(tmp_path):
    """
    Requirement 2 & Acceptance Criteria 2: Mask spatial resizing transforms enforce nearest-neighbor interpolation
    to prevent categorical label blending along boundaries.
    """
    color_dir = tmp_path / "Color_Images"
    seg_dir = tmp_path / "Segmentation"
    color_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)

    dummy_img = Image.new("RGB", (10, 10), color=(0, 0, 0))
    dummy_img.save(color_dir / "sample1.png")

    # Half class 1 (100 -> 1 Trees), half class 8 (800 -> 8 Rocks)
    raw_mask_arr = np.zeros((10, 10), dtype=np.uint16)
    raw_mask_arr[:5, :] = 100
    raw_mask_arr[5:, :] = 800
    Image.fromarray(raw_mask_arr).save(seg_dir / "sample1.png")

    # Resize to non-multiple dimensions
    mask_transform = transforms.Compose([
        transforms.Resize((23, 23), interpolation=transforms.InterpolationMode.NEAREST)
    ])

    dataset = RootTrainMaskDataset(str(tmp_path), transform=None, mask_transform=mask_transform)
    _, mask = dataset[0]

    # Nearest neighbor interpolation must ONLY contain original class IDs (1 and 8) and no blended values (e.g. 2, 3, 4, 5, 6, 7)
    unique_vals = torch.unique(mask).tolist()
    assert set(unique_vals).issubset({1, 8}), f"Found blended label values: {unique_vals}"


def test_global_tensor_accumulation_and_non_destructive_nan_handling():
    """
    Requirement 3 & 4 & Acceptance Criteria 3 & 4:
    - IoU evaluation aggregates dataset-wide intersection and union pixel totals before computing class ratios.
    - Validation loop execution completes without NaN propagation when evaluation batches lack specific target classes.
    """
    evaluator = Evaluator(num_classes=11)

    # Batch 1: Only contains class 0 and class 1. Classes 2..10 are absent in Batch 1.
    pred1 = torch.zeros((1, 11, 10, 10))
    target1 = torch.zeros((1, 10, 10), dtype=torch.long)
    target1[:, :5, :] = 0
    target1[:, 5:, :] = 1
    pred1[0, 0, :5, :] = 10.0  # Perfect pred for class 0
    pred1[0, 1, 5:, :] = 10.0  # Perfect pred for class 1

    evaluator.update(pred1, target1)

    # Batch 2: Only contains class 0 and class 2.
    pred2 = torch.zeros((1, 11, 10, 10))
    target2 = torch.zeros((1, 10, 10), dtype=torch.long)
    target2[:, :5, :] = 0
    target2[:, 5:, :] = 2
    pred2[0, 0, :5, :] = 10.0
    pred2[0, 2, 5:, :] = 10.0

    evaluator.update(pred2, target2)

    # Global accumulation checks:
    # Class 0: 50 + 50 = 100 pixels in intersection and union. IoU = 1.0
    # Class 1: 50 pixels in Batch 1. IoU = 1.0
    # Class 2: 50 pixels in Batch 2. IoU = 1.0
    # Classes 3..10: 0 pixels in union across entire dataset -> NaN per-class IoU

    class_ious = evaluator.get_class_iou()
    assert class_ious[0] == 1.0
    assert class_ious[1] == 1.0
    assert class_ious[2] == 1.0
    for c in range(3, 11):
        assert np.isnan(class_ious[c]), f"Expected class {c} to be NaN (absent), got {class_ious[c]}"

    # mIoU should average valid (non-NaN) classes: (1.0 + 1.0 + 1.0) / 3 = 1.0
    miou = evaluator.get_miou()
    assert not np.isnan(miou), "mIoU should NOT be NaN!"
    assert abs(miou - 1.0) < 1e-6, f"Expected mIoU 1.0, got {miou}"

    # Absent classes check
    absent = evaluator.get_absent_classes()
    assert absent == list(range(3, 11)), f"Expected absent classes 3..10, got {absent}"


def test_absent_classes_explicit_logging(tmp_path):
    """
    Requirement 5 & Acceptance Criteria 5: Evaluation summary reports log absent terrain classes explicitly
    and exclude them from mIoU averages.
    """
    evaluator = Evaluator(num_classes=11)

    # Dataset has pixels for Class 0 (Background) and Class 1 (Trees).
    pred = torch.zeros((2, 11, 20, 20))
    target = torch.zeros((2, 20, 20), dtype=torch.long)
    target[0, :10, :] = 0
    target[0, 10:, :] = 1
    target[1, :, :] = 0

    pred[0, 0, :10, :] = 5.0
    pred[0, 1, 10:, :] = 5.0
    pred[1, 0, :, :] = 5.0

    evaluator.update(pred, target)

    absent = evaluator.get_absent_classes()
    assert len(absent) == 9  # Classes 2..10 are absent

    # Check report generation string
    from Offroad_Segmentation_Scripts.test_segmentation import save_metrics_summary
    results = {
        'mean_iou': evaluator.get_miou(),
        'class_iou': evaluator.get_class_iou()
    }
    output_dir = tmp_path / "reports"
    save_metrics_summary(results, str(output_dir))

    report_file = output_dir / "evaluation_metrics.txt"
    assert report_file.exists()

    content = report_file.read_text()
    assert "Absent (omitted from mIoU)" in content, "Report must explicitly log absent classes!"
