"""
Backward Compatibility Proxy for Offroad_Segmentation_Scripts/test_segmentation.py.
Intercepts legacy validation script invocation and routes to offroad_perception core package.
"""

import sys
import argparse
import warnings
from offroad_perception import (
    load_config,
    evaluate_model,
    CANONICAL_VALUE_MAP as value_map,
    CANONICAL_CLASS_NAMES as class_names,
    CANONICAL_NUM_CLASSES as n_classes,
    CANONICAL_COLOR_PALETTE as color_palette,
    convert_mask,
    mask_to_color,
    MaskDataset,
    compute_iou,
    compute_dice,
    compute_pixel_accuracy,
)
from offroad_perception.models import SegmentationHeadConvNeXt


def main():
    warnings.warn(
        "Offroad_Segmentation_Scripts/test_segmentation.py is deprecated and will be removed in a future release. "
        "Please use 'python -m offroad_perception.cli eval --config <config.yaml>' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("\n[Compatibility Proxy] Redirecting legacy validation invocation to offroad_perception core package...\n")

    parser = argparse.ArgumentParser(description="Legacy segmentation test script proxy")
    parser.add_argument("--model_path", type=str, default=None, help="Path to trained model weights")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to validation dataset")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save predictions")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for validation")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples")
    args, _ = parser.parse_known_args()

    config = load_config()

    if args.data_dir:
        config.dataset.test_dir = args.data_dir
    if args.output_dir:
        config.output.output_dir = args.output_dir
    if args.batch_size:
        config.training.batch_size = args.batch_size

    evaluate_model(config, checkpoint_path=args.model_path)


if __name__ == "__main__":
    main()
