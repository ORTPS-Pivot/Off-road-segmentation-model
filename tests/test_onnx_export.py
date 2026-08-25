"""
Tests for ONNX opset 16 export of unified model graph.
"""

import os
import tempfile
import torch
import onnx
from trt_exporter.model import load_full_model
from trt_exporter.builder import export_onnx


def test_onnx_opset16_export():
    model = load_full_model(target_w=476, target_h=266)
    dummy_input = torch.randn(1, 3, 266, 476)

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "test_model.onnx")
        export_onnx(model, dummy_input, onnx_path, opset_version=16)

        assert os.path.exists(onnx_path)
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        opset_version = onnx_model.opset_import[0].version
        assert opset_version == 16
