"""
TensorRT Engine Runner for executing inference using compiled TensorRT engines
or runtime fallback packages.
"""

import os
import json
import torch
import numpy as np
import onnxruntime as ort

try:
    import tensorrt as trt
    HAS_TRT = True
except ImportError:
    HAS_TRT = False
    trt = None


class TRTEngineRunner:
    """
    Inference runner for TensorRT engines with support for CUDA context execution
    and fallback ONNX runtime execution.
    """
    def __init__(self, engine_path, onnx_path=None):
        self.engine_path = engine_path
        self.onnx_path = onnx_path
        self.mode = "onnxruntime"
        self.session = None
        self.context = None
        self.engine = None
        self.input_name = "input"

        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"Engine file not found: {engine_path}")

        with open(engine_path, "rb") as f:
            header = f.read(16)

        if header.startswith(b"TRT_FALLBACK_PKG"):
            # Fallback package container
            with open(engine_path, "rb") as f:
                f.seek(16)
                meta_len = int.from_bytes(f.read(4), byteorder="big")
                meta_bytes = f.read(meta_len)
                meta = json.loads(meta_bytes.decode("utf-8"))
                onnx_bytes = f.read()

            self.session = ort.InferenceSession(onnx_bytes)
            self.input_name = self.session.get_inputs()[0].name
            self.mode = "onnxruntime"
        elif HAS_TRT and torch.cuda.is_available():
            try:
                logger = trt.Logger(trt.Logger.WARNING)
                runtime = trt.Runtime(logger)
                with open(engine_path, "rb") as f:
                    self.engine = runtime.deserialize_cuda_engine(f.read())
                self.context = self.engine.create_execution_context()
                self.mode = "tensorrt"
            except Exception as e:
                print(f"Failed to load native TensorRT engine on GPU ({e}). Falling back to ONNX Runtime session.")
                if onnx_path and os.path.exists(onnx_path):
                    self.session = ort.InferenceSession(onnx_path)
                    self.input_name = self.session.get_inputs()[0].name
                    self.mode = "onnxruntime"
                else:
                    raise RuntimeError(f"Could not load engine or ONNX fallback for {engine_path}")
        else:
            # Try to load as ONNX file directly or look for onnx_path
            if onnx_path and os.path.exists(onnx_path):
                self.session = ort.InferenceSession(onnx_path)
            else:
                self.session = ort.InferenceSession(engine_path)
            self.input_name = self.session.get_inputs()[0].name
            self.mode = "onnxruntime"

    def infer(self, input_tensor):
        """
        Executes inference on input tensor (PyTorch Tensor or NumPy Array).
        Returns logits numpy array (B, C, H, W).
        """
        if isinstance(input_tensor, torch.Tensor):
            input_np = input_tensor.detach().cpu().numpy()
        else:
            input_np = np.asarray(input_tensor)

        input_np = np.ascontiguousarray(input_np, dtype=np.float32)

        if self.mode == "tensorrt" and self.context is not None:
            # Execute TRT CUDA context inference
            return self._infer_trt(input_np)
        else:
            outputs = self.session.run(None, {self.input_name: input_np})
            return outputs[0]

    def _infer_trt(self, input_np):
        # PyTorch CUDA tensor bindings
        d_input = torch.from_numpy(input_np).cuda()
        d_output = torch.empty((input_np.shape[0], 11, input_np.shape[2], input_np.shape[3]), dtype=torch.float32, device="cuda")
        
        bindings = [int(d_input.data_ptr()), int(d_output.data_ptr())]
        self.context.execute_v2(bindings)
        return d_output.cpu().numpy()

    def __call__(self, input_tensor):
        return self.infer(input_tensor)
