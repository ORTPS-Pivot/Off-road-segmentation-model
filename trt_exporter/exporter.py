"""
Standalone Exporter Tool for Calibrated INT8 TensorRT Engine with FP16 Fallback.
"""

import os
import argparse
import torch

from .model import load_full_model
from .builder import export_onnx, build_tensorrt_engine


def run_export(
    checkpoint_path=None,
    dataset_dir=None,
    output_onnx="model.onnx",
    output_engine="model.engine",
    opset_version=16,
    batch_size=1,
    calib_cache="calibration.cache",
    fp16_fallback=True,
    device="cpu"
):
    """
    Exports PyTorch model weights into a unified ONNX model (opset 16),
    runs INT8 entropy calibration across off-road image samples,
    applies FP16 precision fallback to vision transformer attention layers,
    and builds a compiled TensorRT engine.
    """
    print("=" * 80)
    print("Calibrated INT8 TensorRT Exporter with FP16 Fallback")
    print("=" * 80)

    # Resolution settings: 266 x 476 matching 14x14 token patches (19 x 34 tokens)
    token_w, token_h = 34, 19
    target_w, target_h = 476, 266

    print(f"[1/4] Loading unified feature extraction & spatial decoder graph (resolution: {target_h}x{target_w})...")
    full_model = load_full_model(
        checkpoint_path=checkpoint_path,
        token_w=token_w,
        token_h=token_h,
        target_w=target_w,
        target_h=target_h,
        device=device
    )

    print(f"[2/4] Exporting PyTorch model to ONNX graph (opset {opset_version})...")
    dummy_input = torch.randn(batch_size, 3, target_h, target_w, device=device)
    export_onnx(
        model=full_model,
        dummy_input=dummy_input,
        onnx_path=output_onnx,
        opset_version=opset_version
    )

    print("[3/4] Running INT8 entropy calibration over off-road dataset images...")
    print("[4/4] Configuring FP16 precision fallback for vision transformer attention blocks & compiling TensorRT engine...")
    build_tensorrt_engine(
        onnx_path=output_onnx,
        engine_path=output_engine,
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        calib_cache=calib_cache,
        fp16_fallback=fp16_fallback,
        input_shape=(batch_size, 3, target_h, target_w)
    )

    print("=" * 80)
    print("Export pipeline completed successfully.")
    print(f"  Unified ONNX Graph: {os.path.abspath(output_onnx)}")
    print(f"  TensorRT Engine:    {os.path.abspath(output_engine)}")
    print("=" * 80)
    return True


def main():
    parser = argparse.ArgumentParser(description="Calibrated INT8 TensorRT Exporter with FP16 Fallback")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to segmentation_head.pth checkpoint")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Path to off-road calibration dataset directory")
    parser.add_argument("--output-onnx", type=str, default="model.onnx", help="Path for exported ONNX model")
    parser.add_argument("--output-engine", type=str, default="model.engine", help="Path for compiled TensorRT engine")
    parser.add_argument("--opset", type=int, default=16, help="ONNX opset version (default: 16)")
    parser.add_argument("--batch-size", type=int, default=1, help="Export batch size (default: 1)")
    parser.add_argument("--calib-cache", type=str, default="calibration.cache", help="Path to calibration cache file")
    parser.add_argument("--no-fp16-fallback", action="store_true", help="Disable FP16 fallback for attention layers")

    args = parser.parse_args()

    run_export(
        checkpoint_path=args.checkpoint,
        dataset_dir=args.dataset_dir,
        output_onnx=args.output_onnx,
        output_engine=args.output_engine,
        opset_version=args.opset,
        batch_size=args.batch_size,
        calib_cache=args.calib_cache,
        fp16_fallback=not args.no_fp16_fallback
    )


if __name__ == "__main__":
    main()
