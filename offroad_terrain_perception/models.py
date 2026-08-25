import os
import logging
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np

from offroad_terrain_perception.constants import N_CLASSES, CLASS_NAMES

logger = logging.getLogger(__name__)

class SegmentationHeadConvNeXt(nn.Module):
    """
    ConvNeXt-style segmentation head operating on patch token embeddings.
    """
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


class TerrainPerceptionModel(nn.Module):
    """
    Unified end-to-end off-road terrain segmentation perception pipeline.
    Combines DINOv2 backbone with ConvNeXt segmentation head.
    """
    def __init__(self, model_path=None, device=None, in_w=476, in_h=266, n_classes=N_CLASSES):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.w = in_w
        self.h = in_h
        self.n_classes = n_classes

        # Preprocessing transforms matching model training resolution
        self.transform = transforms.Compose([
            transforms.Resize((self.h, self.w)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        logger.info("Loading DINOv2 backbone (dinov2_vits14)...")
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        self.backbone.eval()
        self.backbone.to(self.device)

        # Infer token embedding dimension dynamically
        dummy = torch.randn(1, 3, self.h, self.w).to(self.device)
        with torch.no_grad():
            tokens = self.backbone.forward_features(dummy)["x_norm_patchtokens"]
        embed_dim = tokens.shape[2]

        self.head = SegmentationHeadConvNeXt(embed_dim, self.n_classes, self.w // 14, self.h // 14).to(self.device)

        if model_path and os.path.exists(model_path):
            logger.info(f"Loading segmentation head weights from {model_path}")
            self.head.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            if model_path:
                logger.warning(f"Model path '{model_path}' does not exist. Initializing head with default weights.")
            else:
                logger.info("No model_path specified. Using initialized segmentation head.")

        self.head.eval()

    def preprocess(self, img_input):
        """
        Convert input image (np.ndarray BGR/RGB or PIL.Image) to preprocessed Tensor.
        """
        if isinstance(img_input, np.ndarray):
            if img_input.ndim == 3 and img_input.shape[2] == 3:
                pil_img = Image.fromarray(cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB))
            else:
                pil_img = Image.fromarray(img_input)
        elif isinstance(img_input, Image.Image):
            pil_img = img_input
        elif isinstance(img_input, torch.Tensor):
            if img_input.dim() == 3:
                img_input = img_input.unsqueeze(0)
            return img_input.to(self.device)
        else:
            raise ValueError(f"Unsupported image input type: {type(img_input)}")

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        return tensor

    @torch.no_grad()
    def predict(self, img_input, return_logits=False):
        """
        Run inference on image input.
        
        Args:
            img_input (np.ndarray, PIL.Image, or torch.Tensor): Input image frame.
            return_logits (bool): If True, also return probability/logits map.
            
        Returns:
            tuple: (pred_mask, logits_np)
                pred_mask (np.ndarray): HxW uint8 mask array matching original input dimensions.
                logits_np (np.ndarray or None): CxHxW float32 logits array if return_logits=True.
        """
        orig_h, orig_w = None, None
        if isinstance(img_input, np.ndarray):
            orig_h, orig_w = img_input.shape[:2]

        tensor = self.preprocess(img_input)

        tokens = self.backbone.forward_features(tensor)["x_norm_patchtokens"]
        logits = self.head(tokens)

        logits = F.interpolate(
            logits,
            size=(self.h, self.w),
            mode="bilinear",
            align_corners=False
        )

        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        if orig_h is not None and orig_w is not None and (orig_h, orig_w) != (self.h, self.w):
            pred_mask = cv2.resize(pred_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        logits_np = None
        if return_logits:
            logits_np = logits.squeeze(0).cpu().numpy()
            if orig_h is not None and orig_w is not None and (orig_h, orig_w) != (self.h, self.w):
                logits_resized = np.zeros((self.n_classes, orig_h, orig_w), dtype=np.float32)
                for c in range(self.n_classes):
                    logits_resized[c] = cv2.resize(logits_np[c], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                logits_np = logits_resized

        return pred_mask, logits_np
