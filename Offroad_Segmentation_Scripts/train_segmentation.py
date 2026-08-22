"""
Backward Compatibility Proxy for Offroad_Segmentation_Scripts/train_segmentation.py.
Intercepts legacy script invocation and routes to offroad_perception core package.
"""

import sys
import warnings
from offroad_perception import (
    load_config,
    train_model,
    CANONICAL_VALUE_MAP as value_map,
    CANONICAL_NUM_CLASSES as n_classes,
    convert_mask,
    MaskDataset,
    compute_iou,
    compute_dice,
    compute_pixel_accuracy,
)
from offroad_perception.models import SegmentationHeadConvNeXt


def main():
    warnings.warn(
        "Offroad_Segmentation_Scripts/train_segmentation.py is deprecated and will be removed in a future release. "
        "Please use 'python -m offroad_perception.cli train --config <config.yaml>' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("\n[Compatibility Proxy] Redirecting legacy training invocation to offroad_perception core package...\n")
    config = load_config()
    train_model(config)


if __name__ == "__main__":
    main()
