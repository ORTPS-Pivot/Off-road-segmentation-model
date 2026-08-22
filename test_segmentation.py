"""
Backward Compatibility Proxy for test_segmentation.py.
Intercepts legacy evaluation script invocation and routes to offroad_perception core package.
"""

import sys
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
    draw_labels,
    build_dashboard,
    MaskDataset,
    compute_iou,
    compute_pixel_accuracy,
)
from offroad_perception.models import SegmentationHeadConvNeXt


def main():
    warnings.warn(
        "test_segmentation.py is deprecated and will be removed in a future release. "
        "Please use 'python -m offroad_perception.cli eval --config <config.yaml>' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("\n[Compatibility Proxy] Redirecting legacy evaluation invocation to offroad_perception core package...\n")
    config = load_config()
    evaluate_model(config)


if __name__ == "__main__":
    main()
