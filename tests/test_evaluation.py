"""
Tests for evaluation utility and mIoU degradation metrics.
"""

import os
import tempfile
import torch
import numpy as np
from trt_exporter.model import load_full_model
from trt_exporter.builder import export_onnx, build_tensorrt_engine
from trt_exporter.evaluator import compute_metrics_per_class, run_evaluation


def test_compute_metrics_per_class():
    pred_logits = torch.randn(2, 11, 266, 476)
    target_masks = torch.randint(0, 11, (2, 266, 476))

    mean_iou, class_ious, overall_acc, class_accs = compute_metrics_per_class(pred_logits, target_masks)
    assert len(class_ious) == 11
    assert len(class_accs) == 11
    assert 0.0 <= overall_acc <= 1.0
    assert 0.0 <= mean_iou <= 1.0


def test_run_evaluation_pipeline():
    model = load_full_model(target_w=476, target_h=266)
    dummy_input = torch.randn(1, 3, 266, 476)

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "model.onnx")
        engine_path = os.path.join(tmpdir, "model.engine")
        output_dir = os.path.join(tmpdir, "predictions")

        export_onnx(model, dummy_input, onnx_path, opset_version=16)
        build_tensorrt_engine(onnx_path, engine_path, dataset_dir=tmpdir)

        results = run_evaluation(
            checkpoint_path=None,
            engine_path=engine_path,
            onnx_path=onnx_path,
            data_dir=tmpdir,
            output_dir=output_dir
        )

        assert "pytorch_miou" in results
        assert "trt_miou" in results
        assert "miou_degradation" in results
        assert results["miou_degradation"] < 0.01
        assert results["passed"] is True
        assert os.path.exists(os.path.join(output_dir, "masks"))
        assert os.path.exists(os.path.join(output_dir, "masks_color"))
        assert os.path.exists(os.path.join(output_dir, "overlay"))
