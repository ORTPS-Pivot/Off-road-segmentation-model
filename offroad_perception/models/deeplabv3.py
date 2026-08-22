"""
DeepLabV3 Model Wrapper for Off-Road Terrain Perception.
"""

import torch
import torch.nn as nn
import torchvision
from typing import Optional
from ..config import Config, load_config
from ..taxonomy import CANONICAL_NUM_CLASSES


def build_deeplabv3_model(config: Optional[Config] = None) -> nn.Module:
    """
    Build DeepLabV3 model configured for canonical 11-class segmentation.

    Args:
        config: Config object.

    Returns:
        torch.nn.Module (DeepLabV3 model)
    """
    if config is None:
        config = load_config()

    num_classes = config.taxonomy.get("num_classes", CANONICAL_NUM_CLASSES)

    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights="DEFAULT"
    )

    model.classifier[4] = nn.Conv2d(
        256,
        num_classes,
        kernel_size=1
    )

    return model
