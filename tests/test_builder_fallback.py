"""
Tests for TensorRT Builder and FP16 fallback configuration.
"""

import os
import tempfile
import torch
from trt_exporter.model import load_full_model
from trt_exporter.builder import export_onnx, build_tensorrt_engine, configure_precision_fallbacks
from trt_exporter.runner import TRTEngineRunner


class MockLayer:
    def __init__(self, name):
        self.name = name
        self.precision = None
        self.num_outputs = 1
        self.output_type = None

    def get_output_type(self, idx):
        return self.output_type

    def set_output_type(self, idx, dtype):
        self.output_type = dtype


class MockNetwork:
    def __init__(self, layer_names):
        self.layers = [MockLayer(name) for name in layer_names]
        self.num_layers = len(self.layers)

    def get_layer(self, idx):
        return self.layers[idx]


def test_configure_precision_fallbacks():
    mock_layers = [
        "backbone.blocks.0.attn.qkv",
        "backbone.blocks.0.attn.proj",
        "head.stem.0",
        "head.block.0",
        "head.classifier"
    ]
    mock_net = MockNetwork(mock_layers)
    attn_layers, decoder_layers = configure_precision_fallbacks(mock_net, fp16_fallback=True)

    assert len(attn_layers) == 2
    assert len(decoder_layers) == 3
    assert "backbone.blocks.0.attn.qkv" in attn_layers
    assert "head.classifier" in decoder_layers


def test_build_tensorrt_engine_and_run():
    model = load_full_model(target_w=476, target_h=266)
    dummy_input = torch.randn(1, 3, 266, 476)

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "model.onnx")
        engine_path = os.path.join(tmpdir, "model.engine")
        calib_cache = os.path.join(tmpdir, "calibration.cache")

        export_onnx(model, dummy_input, onnx_path, opset_version=16)
        success = build_tensorrt_engine(
            onnx_path=onnx_path,
            engine_path=engine_path,
            dataset_dir=tmpdir,
            batch_size=1,
            calib_cache=calib_cache,
            fp16_fallback=True
        )

        assert success
        assert os.path.exists(engine_path)

        runner = TRTEngineRunner(engine_path=engine_path, onnx_path=onnx_path)
        logits = runner.infer(dummy_input)
        assert logits.shape == (1, 11, 266, 476)
