import os
import unittest
import numpy as np
import torch
from PIL import Image

from offroad_terrain_perception import (
    VALUE_MAP,
    CLASS_NAMES,
    N_CLASSES,
    COLOR_PALETTE,
    convert_mask,
    mask_to_color,
    draw_labels,
    build_dashboard,
    extract_detections,
    compute_iou,
    compute_pixel_accuracy,
    compute_dice,
    SegmentationHeadConvNeXt,
    TerrainPerceptionModel,
)


class TestPerceptionLibrary(unittest.TestCase):
    """
    Test suite for core Python library functions operating in non-ROS environment.
    """

    def test_constants(self):
        self.assertEqual(len(VALUE_MAP), 11)
        self.assertEqual(len(CLASS_NAMES), 11)
        self.assertEqual(N_CLASSES, 11)
        self.assertEqual(COLOR_PALETTE.shape, (11, 3))

    def test_mask_conversion_and_colorization(self):
        raw_mask_data = np.zeros((100, 100), dtype=np.uint16)
        raw_mask_data[10:30, 10:30] = 100  # Trees
        raw_mask_data[40:60, 40:60] = 800  # Rocks

        pil_raw = Image.fromarray(raw_mask_data)
        converted_pil = convert_mask(pil_raw)
        converted_np = np.array(converted_pil)

        self.assertEqual(converted_np[20, 20], 1) # Class ID 1 (Trees)
        self.assertEqual(converted_np[50, 50], 8) # Class ID 8 (Rocks)

        color_mask = mask_to_color(converted_np)
        self.assertEqual(color_mask.shape, (100, 100, 3))
        # Color for Trees: [34, 139, 34]
        np.testing.assert_array_equal(color_mask[20, 20], COLOR_PALETTE[1])

    def test_detection_extraction(self):
        mask = np.zeros((200, 200), dtype=np.uint8)
        # Create a 40x40 block of Rocks (class 8, area = 1600 > 800)
        mask[20:60, 20:60] = 8

        detections = extract_detections(mask, min_area=800, exclude_classes={0})
        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det['class_id'], 8)
        self.assertEqual(det['class_name'], 'Rocks')
        self.assertEqual(det['bbox'], (20, 20, 40, 40))
        self.assertGreaterEqual(det['score'], 0.0)

    def test_visualization_dashboard(self):
        camera = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:90, 10:90] = 1 # Trees
        color_mask = mask_to_color(mask)

        overlay = draw_labels(camera, mask, min_area=100)
        self.assertEqual(overlay.shape, (100, 100, 3))

        dashboard = build_dashboard(camera, color_mask, overlay)
        self.assertEqual(dashboard.shape, (100, 300, 3))

    def test_metrics(self):
        pred = np.zeros((100, 100), dtype=np.uint8)
        target = np.zeros((100, 100), dtype=np.uint8)
        pred[:50, :] = 1
        target[:50, :] = 1

        miou, class_ious = compute_iou(pred, target)
        acc = compute_pixel_accuracy(pred, target)
        mdice, _ = compute_dice(pred, target)

        self.assertAlmostEqual(acc, 1.0)
        self.assertAlmostEqual(miou, 1.0)
        self.assertAlmostEqual(mdice, 1.0)

    def test_segmentation_head(self):
        batch_size = 2
        embed_dim = 384
        h_tokens, w_tokens = 19, 34
        head = SegmentationHeadConvNeXt(embed_dim, N_CLASSES, w_tokens, h_tokens)

        dummy_tokens = torch.randn(batch_size, h_tokens * w_tokens, embed_dim)
        logits = head(dummy_tokens)

        self.assertEqual(logits.shape, (batch_size, N_CLASSES, h_tokens, w_tokens))


if __name__ == '__main__':
    unittest.main()
