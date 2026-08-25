"""
Tests for FullSegmentationModel and model loading utilities.
"""

import torch
import pytest
from trt_exporter.model import FullSegmentationModel, load_full_model, SegmentationHeadConvNeXt, n_classes


def test_segmentation_head_forward():
    head = SegmentationHeadConvNeXt(384, n_classes, tokenW=34, tokenH=19)
    tokens = torch.randn(2, 19 * 34, 384)
    logits = head(tokens)
    assert logits.shape == (2, n_classes, 19, 34)


def test_full_model_forward():
    model = FullSegmentationModel(target_w=476, target_h=266)
    model.eval()
    dummy_input = torch.randn(1, 3, 266, 476)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (1, n_classes, 266, 476)


def test_load_full_model():
    model = load_full_model(checkpoint_path=None, target_w=476, target_h=266)
    assert isinstance(model, FullSegmentationModel)
    assert not model.training
