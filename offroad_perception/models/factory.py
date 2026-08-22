"""
Model Factory for creating segmentation models based on YAML configuration.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from ..config import Config, load_config
from .segmentation_head import SegmentationHeadConvNeXt, load_dinov2_backbone
from .deeplabv3 import build_deeplabv3_model


def build_model(
    config: Optional[Config] = None,
    in_channels: Optional[int] = None
) -> Tuple[nn.Module, Optional[nn.Module]]:
    """
    Build segmentation model (and optional backbone) based on configuration.

    Args:
        config: Config object.
        in_channels: Input channel dimension (for ConvNeXt head). If None and arch is dinov2, calculated or inferred.

    Returns:
        Tuple of (model, backbone) where backbone may be None if standalone model (e.g. DeepLabV3).
    """
    if config is None:
        config = load_config()

    arch = config.model.get("arch", "dinov2_convnext").lower()
    num_classes = config.taxonomy.get("num_classes", 11)

    if "dinov2" in arch or "convnext" in arch:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = load_dinov2_backbone(config, device=device)

        patch_size = config.spatial.get("patch_size", 14)
        w = config.spatial.input_width
        h = config.spatial.input_height

        token_w = w // patch_size
        token_h = h // patch_size

        if in_channels is None:
            # Determine embedding dimension by passing dummy tensor through backbone
            dummy = torch.randn(1, 3, h, w).to(device)
            with torch.no_grad():
                tokens = backbone.forward_features(dummy)["x_norm_patchtokens"]
            in_channels = tokens.shape[2]

        model = SegmentationHeadConvNeXt(
            in_channels=in_channels,
            out_channels=num_classes,
            tokenW=token_w,
            tokenH=token_h
        )
        return model, backbone

    elif "deeplab" in arch:
        model = build_deeplabv3_model(config)
        return model, None

    else:
        raise ValueError(f"Unsupported model architecture: '{arch}'")
