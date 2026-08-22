"""
Backward Compatibility Proxy for train_segmentation_deeplabv3.py.
Intercepts legacy DeepLabV3 training invocation and routes to offroad_perception core package.
"""

import sys
import warnings
from pathlib import Path
from offroad_perception import (
    load_config,
    train_model,
    CANONICAL_VALUE_MAP as value_map,
    CANONICAL_NUM_CLASSES as n_classes,
    convert_mask,
    MaskDataset,
    compute_iou,
    compute_pixel_accuracy,
)


def main():
    warnings.warn(
        "train_segmentation_deeplabv3.py is deprecated and will be removed in a future release. "
        "Please use 'python -m offroad_perception.cli train --config configs/deeplabv3_config.yaml' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("\n[Compatibility Proxy] Redirecting legacy DeepLabV3 training to offroad_perception core package...\n")

    repo_dir = Path(__file__).resolve().parent
    deeplab_config = repo_dir / "configs" / "deeplabv3_config.yaml"
    config = load_config(deeplab_config)
    train_model(config)


if __name__ == "__main__":
    main()
