"""
ConvNeXt-style Segmentation Head and DINOv2 Backbone loader.
"""

import torch
import torch.nn as nn
from typing import Optional
from ..config import Config, load_config
from ..taxonomy import CANONICAL_NUM_CLASSES


class SegmentationHeadConvNeXt(nn.Module):
    """ConvNeXt-style lightweight segmentation classifier head."""

    def __init__(self, in_channels: int, out_channels: int, tokenW: int, tokenH: int):
        super().__init__()
        self.H = tokenH
        self.W = tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU()
        )

        self.classifier = nn.Conv2d(128, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)

        x = self.stem(x)
        x = self.block(x)

        return self.classifier(x)


def load_dinov2_backbone(config: Optional[Config] = None, device: Optional[torch.device] = None) -> nn.Module:
    """
    Load DINOv2 Vision Transformer backbone via PyTorch Hub.

    Args:
        config: Config object containing model settings.
        device: torch device (cuda or cpu).

    Returns:
        Loaded PyTorch backbone module in eval mode.
    """
    if config is None:
        config = load_config()

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    repo_or_dir = config.model.get("repo_or_dir", "facebookresearch/dinov2")
    backbone_name = config.model.get("backbone", "dinov2_vits14")

    print(f"Loading backbone '{backbone_name}' from '{repo_or_dir}'...")
    backbone = torch.hub.load(repo_or_dir, backbone_name)
    backbone.eval()
    backbone.to(device)

    return backbone
