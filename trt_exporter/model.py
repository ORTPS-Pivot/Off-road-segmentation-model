"""
Model definitions for unifying feature extraction and spatial decoding into a single graph.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

value_map = {
    0: 0,
    100: 1,
    200: 2,
    300: 3,
    500: 4,
    550: 5,
    600: 6,
    700: 7,
    800: 8,
    7100: 9,
    10000: 10
}

class_names = [
    "Background",
    "Trees",
    "Lush Bushes",
    "Dry Grass",
    "Dry Bushes",
    "Ground Clutter",
    "Flowers",
    "Logs",
    "Rocks",
    "Landscape",
    "Sky"
]

n_classes = len(value_map)

color_palette = np.array([
    [0, 0, 0],
    [34, 139, 34],
    [0, 255, 0],
    [210, 180, 140],
    [139, 90, 43],
    [128, 128, 0],
    [255, 0, 255],
    [139, 69, 19],
    [128, 128, 128],
    [160, 82, 45],
    [135, 206, 235]
], dtype=np.uint8)

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H = tokenH
        self.W = tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, 7, padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(128, 128, 7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, 1),
            nn.GELU()
        )

        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)


class FullSegmentationModel(nn.Module):
    """
    Unified PyTorch module combining DINOv2 vision transformer feature extraction
    and ConvNeXt spatial decoding into a single exportable graph.
    """
    def __init__(self, backbone=None, head=None, token_w=34, token_h=19, target_w=476, target_h=266):
        super().__init__()
        if backbone is None:
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        else:
            self.backbone = backbone

        if head is None:
            self.head = SegmentationHeadConvNeXt(384, n_classes, token_w, token_h)
        else:
            self.head = head

        self.target_size = (target_h, target_w)

    def forward(self, x):
        features = self.backbone.forward_features(x)
        tokens = features["x_norm_patchtokens"]
        logits = self.head(tokens)
        logits = F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)
        return logits


def load_full_model(checkpoint_path=None, token_w=34, token_h=19, target_w=476, target_h=266, device="cpu"):
    """
    Loads DINOv2 backbone and ConvNeXt segmentation head into a unified FullSegmentationModel.
    Loads checkpoint weights if provided and existing.
    """
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.eval()
    backbone.to(device)

    head = SegmentationHeadConvNeXt(384, n_classes, token_w, token_h).to(device)
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        head.load_state_dict(state_dict)

    head.eval()
    full_model = FullSegmentationModel(
        backbone=backbone,
        head=head,
        token_w=token_w,
        token_h=token_h,
        target_w=target_w,
        target_h=target_h
    ).to(device)
    full_model.eval()
    return full_model
